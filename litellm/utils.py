"""Utility helpers for LiteLLM core request handling and provider support."""

# from __future__ import annotations must be the first non-comment statement
from __future__ import annotations

import ast
import asyncio
import base64
import binascii
import contextlib
import contextvars
import copy
import datetime
import hashlib
import importlib.util
import inspect
import io
import itertools
import json
import logging
import os
import random
import re
import struct
import subprocess

# What is this?
## Generic utils.py file. Problem-specific utils (e.g. 'cost calculation), should all be in `litellm_core_utils/`.
import textwrap
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial, wraps
from importlib import resources
from inspect import iscoroutine
from io import StringIO
from os.path import abspath, dirname, join
from pathlib import PurePath
from types import MappingProxyType

import dotenv
import httpx
import openai
from httpx import Proxy
from httpx._utils import get_environment_proxies
from openai.lib import _parsing, _pydantic  # pyright: ignore[reportPrivateUsage]  # OpenAI parser module is private
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config

import litellm

# audio_utils.utils is lazy-loaded - only imported when needed for transcription calls
import litellm.litellm_core_utils.json_validation_rule
from litellm._internal_context import inside_retrying_call, is_internal_call, is_resent_failure, retrying_call
from litellm._lazy_imports import (
    _get_modified_max_tokens,
    get_message_has_media,
    get_messages_reach_token_count,
    get_openai_tokenizer_encoding,
    get_token_counter_new,
)
from litellm._logging import redact_secrets
from litellm._uuid import uuid
from litellm.constants import (
    DEFAULT_CHAT_COMPLETION_PARAM_VALUES,
    DEFAULT_EMBEDDING_PARAM_VALUES,
    DEFAULT_MAX_LRU_CACHE_SIZE,
    DEFAULT_MINIMUM_PROMPT_CACHE_TOKEN_COUNT,
    DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_TRIM_RATIO,
    FUNCTION_DEFINITION_TOKEN_COUNT,
    GNANI_REJECTED_OPENAI_TRANSCRIPTION_PARAMS,
    HF_CONFIG_FETCH_TIMEOUT_SECONDS,
    HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS,
    INITIAL_RETRY_DELAY,
    JITTER,
    MAX_RETRY_DELAY,
    MAX_TOKEN_TRIMMING_ATTEMPTS,
    MINIMUM_PROMPT_CACHE_TOKEN_COUNT_OVERRIDE,
    MODEL_INFO_CACHE_SIZE,
    NON_INFERENCE_CALL_TYPES,
    OLLAMA_PROVIDERS,
    OPENAI_EMBEDDING_PARAMS,
    PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO,
    PROVIDERS_WHOSE_MODEL_INFO_COMES_FROM_A_SERVER,
    PROVIDERS_WITH_RUNTIME_MODEL_INFO_LOOKUPS,
    RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE,
    SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS,
    SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY,
    TOGETHER_AI_API_KEY_ENV_VARS,
    TOOL_CHOICE_OBJECT_TOKEN_COUNT,
)
from litellm.cost.row_configs import with_row_configs
from litellm.integrations.custom_logger_v2.enums import Field, Hook
from litellm.litellm_core_utils.agentic_followup_failure import is_agentic_followup_failure
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    HOSTED_TOOL_CHOICE_TYPES,
    chat_allowed_tools_tool_choice,
    parse_allowed_tools_tool_choice_or_refuse,
)
from litellm.litellm_core_utils.attempt_settlement import mark_attempt_answered
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    apply_best_effort_alias,
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    bind_budget_reservation_to_callbacks,
    callable_of,
    coerce_token_limit,
    has_attributes,
    iter_items,
    json_contains,
    normalize_drop_params,
    require_attributes,
    subscript,
    unbind_budget_reservation_from_callbacks,
)
from litellm.litellm_core_utils.fallback_generalizations import (
    match_capability_generalizations,
    match_fill_missing_generalizations,
)
from litellm.litellm_core_utils.fallback_utils import (
    aopen_fallback_attempt_stream,
    checked_fallback_attempt,
    open_fallback_attempt_stream,
    report_failed_sync_fallback_attempt,
    uses_fallbacks,
    without_global_fallbacks,
)
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    fetch_registration_document,
    model_cost_inputs,
)
from litellm.litellm_core_utils.model_cost_table import (
    AliasedCostEntry,
    FailedLookup,
    Landing,
    VersionCached,
    changed_in_place,
    model_cost_version,
)
from litellm.litellm_core_utils.model_cost_table import (
    published as published_model_cost,
)
from litellm.litellm_core_utils.model_param_helper import peek_reasoning_summary_aliases
from litellm.litellm_core_utils.model_retirement import is_hidden_as_retired
from litellm.litellm_core_utils.offline_mode import is_offline_mode
from litellm.litellm_core_utils.on_end_byte_stream import (
    OnEndAsyncByteStream,
    OnEndSyncByteStream,
    StreamClosedEarly,
    StreamCompleted,
    StreamEnd,
    StreamFailed,
)
from litellm.litellm_core_utils.reasoning_effort_utils import turns_reasoning_off
from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload
from litellm.litellm_core_utils.tokenizer import strip_special_tokens
from litellm.litellm_core_utils.tool_fields import (
    MalformedField,
    resolve_deployment_request_fields,
    tools_without_hosted_mcp,
)
from litellm.llms.custom_httpx.first_output_deadline import first_output_miss_or
from litellm.rust_bridge import tokenizer as tokenizer_dispatch
from litellm.rust_bridge._rust import ModelCostMap, RustPrices, RustRegistered
from litellm.rust_bridge.catalog import decision
from litellm.rust_bridge.configuration import Decision

_CachingHandlerResponse = None
_LLMCachingHandler = None
_CustomGuardrail = None


@lru_cache(maxsize=None)
def _accepts_fallback_depth_kwarg_for_class(cls: type) -> bool:
    """
    Whether cls's async_post_call_failure_deployment_hook override accepts a
    fallback_depth keyword, cached per class so a signature the base class added after a
    subscriber's override was written (e.g. the PR's own earlier 3-arg proof-of-fix
    example) doesn't raise TypeError - swallowed at debug level - on every call.
    """
    params: Final = inspect.signature(cls.async_post_call_failure_deployment_hook).parameters
    return "fallback_depth" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _snapshot_exception_for_hook(exception: Exception) -> Exception:
    """
    A same-class copy of exception that skips __init__ (many litellm exceptions require
    constructor args beyond what .args carries, so copy.copy's pickle-based reconstruction
    fails on them). Handed to failure-hook callbacks instead of the live object so a
    callback setting e.g. exception.status_code cannot change the status code the real
    caller actually receives. Falls back to the live object if snapshotting fails for a
    type this doesn't anticipate, since the real exception must still reach the callback.
    """
    try:
        cls: Final = type(exception)
        snapshot: Final = cls.__new__(cls)
        snapshot.__dict__.update(exception.__dict__)
        snapshot.args = exception.args
        snapshot.__traceback__ = exception.__traceback__
        snapshot.__cause__ = exception.__cause__
        snapshot.__context__ = exception.__context__
        # Setting __cause__ implicitly forces __suppress_context__ to True (CPython
        # behavior for `raise ... from ...`), so this must be set after, not before.
        snapshot.__suppress_context__ = exception.__suppress_context__
        return snapshot
    except Exception:  # noqa: BLE001  # any snapshot failure must fall back to the live object, not break the failure path
        return exception


def _get_cached_custom_guardrail():
    """
    Get cached CustomGuardrail class.
    Lazy imports on first call to avoid loading custom_guardrail at import time.
    Subsequent calls use cached class for better performance.
    """
    global _CustomGuardrail
    if _CustomGuardrail is None:
        from litellm.integrations.custom_guardrail import CustomGuardrail

        _CustomGuardrail = CustomGuardrail
    return _CustomGuardrail


def _get_cached_llm_caching_handler():
    """
    Get cached LLMCachingHandler class.
    Lazy imports on first call to avoid loading caching_handler at import time.
    Subsequent calls use cached class for better performance.
    """
    global _LLMCachingHandler
    if _LLMCachingHandler is None:
        from litellm.caching.caching_handler import LLMCachingHandler

        _LLMCachingHandler = LLMCachingHandler
    return _LLMCachingHandler


# Cached lazy import for audio_utils.utils
# Module-level cache to avoid repeated imports while preserving memory benefits
_audio_utils_module = None


def _get_cached_audio_utils():
    """
    Get cached audio_utils.utils module.
    Lazy imports on first call to avoid loading audio_utils.utils at import time.
    Subsequent calls use cached module for better performance.
    """
    global _audio_utils_module
    if _audio_utils_module is None:
        import litellm.litellm_core_utils.audio_utils.utils

        _audio_utils_module = litellm.litellm_core_utils.audio_utils.utils
    return _audio_utils_module


from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper as _TextCompletionStreamWrapper
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    AllPromptValues,
    ChatCompletionAssistantToolCall,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
    HttpxBinaryResponseContent,
    OpenAITextCompletionUserMessage,
    OpenAIWebSearchOptions,
)
from litellm.types.utils import (
    ABOVE_THRESHOLD_COST_KEY_PATTERN,
    API_KEY_UPSTREAM_PARAMS,
    DEPLOYMENT_SCOPED_RATE_LIMIT_FIELDS,
    DEPLOYMENT_SCOPED_TOKEN_LIMIT_FIELDS,
    OPENAI_RESPONSE_HEADERS,
    AdminApiKeySecretReference,
    CallTypes,
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    CostPerToken,
    CredentialApiKeySecretReference,
    CredentialItem,
    CustomHuggingfaceTokenizer,
    Delta,
    Embedding,
    EmbeddingResponse,
    Function,
    ImageResponse,
    LlmProviders,
    LlmProvidersSet,
    LLMResponseTypes,
    Message,
    ModelInfo,
    ModelInfoBase,
    ModelResponse,
    ModelResponseStream,
    ProviderField,
    ProviderSpecificModelInfo,
    RawRequestTypedDict,
    SandboxProviders,
    SearchProviders,
    SelectTokenizerResponse,
    StreamingChoices,
    TranscriptionResponse,
    Usage,
    credential_api_key_secret_reference,
    is_litellm_owned_kwarg,
)
from litellm.types.utils import (
    FileTypes as _FileTypes,
)
from litellm.types.utils import (
    TextChoices as _TextChoices,
)
from litellm.types.utils import (
    TextCompletionResponse as _TextCompletionResponse,
)

_CALL_TYPE_ENUM_MAP: Final[Mapping[str, CallTypes]] = {ct.value: ct for ct in CallTypes}
_DEPLOYMENT_HOOK_CALL_TYPES: Final[Mapping[str, CallTypes]] = {
    value: ct for value, ct in _CALL_TYPE_ENUM_MAP.items() if ct is not CallTypes.alist_batches
}
_BACKFILL_MODES: Final[frozenset[str]] = frozenset({"chat", "responses"})

# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan


try:
    # Python 3.9+
    with (
        resources.files("litellm.litellm_core_utils.tokenizers")
        .joinpath("anthropic_tokenizer.json")
        .open("r", encoding="utf-8") as f
    ):
        json_data = TypeAdapter(object).validate_python(json.load(f))
except (ImportError, AttributeError, TypeError):
    with resources.open_text("litellm.litellm_core_utils.tokenizers", "anthropic_tokenizer.json") as f:
        json_data = TypeAdapter(object).validate_python(json.load(f))

# Convert to str (if necessary)
claude_json_str = json.dumps(json_data)
import importlib.metadata
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Sized,
)
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, Protocol, TypeAlias, TypeVar, cast, runtime_checkable

from typing_extensions import assert_never

FileTypes: TypeAlias = _FileTypes
TextChoices: TypeAlias = _TextChoices
TextCompletionResponse: TypeAlias = _TextCompletionResponse
TextCompletionStreamWrapper: TypeAlias = _TextCompletionStreamWrapper

from litellm import utils as litellm_utils

# These are lazy loaded via __getattr__
from litellm.llms.base_llm.base_utils import (
    BaseLLMModelInfo,
    BaseTokenCounter,
    type_to_response_format_param,
)

if TYPE_CHECKING:
    # Heavy types that are only needed for type checking; avoid importing
    # their modules at runtime during `litellm` import.
    from litellm.caching.caching_handler import (
        CachingHandlerResponse,
        LLMCachingHandler,
    )
    from litellm.harness.types import Harness
    from litellm.integrations.custom_logger import CustomLogger

    # Type stubs for lazy-loaded functions and classes
    from litellm.litellm_core_utils.cached_imports import (
        get_coroutine_checker,
        get_litellm_logging_class,
        get_set_callbacks,
    )
    from litellm.litellm_core_utils.core_helpers import (
        get_litellm_metadata_from_kwargs,
        map_finish_reason,
        process_response_headers,
    )
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.litellm_core_utils.dot_notation_indexing import (
        delete_nested_value,
        is_nested_path,
    )

    # Type stubs for lazy-loaded functions to help mypy understand their types
    # These imports allow mypy to understand the types when these are accessed via __getattr__
    exception_type: Callable[..., Exception]

    from litellm.litellm_core_utils.get_litellm_params import (
        get_base_model_from_litellm_call_metadata,
        get_litellm_params,
    )
    from litellm.litellm_core_utils.get_llm_provider_logic import (
        get_llm_provider,  # pyright: ignore[reportUnusedImport]  # typed re-export of the lazy attribute
        is_non_openai_azure_model,
    )
    from litellm.litellm_core_utils.get_retry_from_policy import (
        get_num_retries_from_retry_policy,
        reset_retry_policy,
    )
    from litellm.litellm_core_utils.get_supported_openai_params import (
        get_supported_openai_params,
    )
    from litellm.litellm_core_utils.llm_request_utils import ensure_extra_body_is_safe
    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
        LiteLLMResponseObjectHandler,
        convert_to_model_response_object,
        convert_to_streaming_response,
        convert_to_streaming_response_async,
        handle_invalid_parallel_tool_calls,
    )
    from litellm.litellm_core_utils.llm_response_utils.get_api_base import get_api_base
    from litellm.litellm_core_utils.llm_response_utils.get_formatted_prompt import (
        get_formatted_prompt,
    )
    from litellm.litellm_core_utils.llm_response_utils.get_headers import (
        get_response_headers,
    )
    from litellm.litellm_core_utils.llm_response_utils.response_metadata import (
        ResponseMetadata,
        update_response_metadata,
    )
    from litellm.litellm_core_utils.redact_messages import (
        LiteLLMLoggingObject,
        redact_message_input_output_from_logging,
    )
    from litellm.litellm_core_utils.rules import Rules
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.litellm_core_utils.thread_pool_executor import BoundedLoggingThreadPoolExecutor
    from litellm.litellm_core_utils.tokenizer import Encoding, HuggingFace
    from litellm.llms.base_llm.anthropic_messages.transformation import (
        BaseAnthropicMessagesConfig,
    )
    from litellm.llms.base_llm.audio_transcription.transformation import (
        BaseAudioTranscriptionConfig,
    )

    # Type stubs for lazy-loaded config classes and types
    from litellm.llms.base_llm.batches.transformation import BaseBatchesConfig
    from litellm.llms.base_llm.containers.transformation import BaseContainerConfig
    from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
    from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
    from litellm.llms.base_llm.extraction.transformation import BaseExtractionConfig
    from litellm.llms.base_llm.files.transformation import BaseFilesConfig
    from litellm.llms.base_llm.google_genai.transformation import (
        BaseGoogleGenAIGenerateContentConfig,
    )
    from litellm.llms.base_llm.harness.transformation import BaseHarnessConfig
    from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
    from litellm.llms.base_llm.image_generation.transformation import (
        BaseImageGenerationConfig,
    )
    from litellm.llms.base_llm.image_variations.transformation import (
        BaseImageVariationConfig,
    )
    from litellm.llms.base_llm.passthrough.transformation import BasePassthroughConfig
    from litellm.llms.base_llm.realtime.http_transformation import (
        BaseRealtimeHTTPConfig,
    )
    from litellm.llms.base_llm.realtime.transformation import BaseRealtimeConfig
    from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
    from litellm.llms.base_llm.sandbox.transformation import BaseSandboxConfig
    from litellm.llms.base_llm.search.transformation import BaseSearchConfig
    from litellm.llms.base_llm.text_to_speech.transformation import (
        BaseTextToSpeechConfig,
    )
    from litellm.llms.base_llm.vector_store.transformation import BaseVectorStoreConfig
    from litellm.llms.base_llm.vector_store_files.transformation import (
        BaseVectorStoreFilesConfig,
    )
    from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
    from litellm.llms.bedrock.common_utils import BedrockModelInfo, BedrockRoute
    from litellm.llms.bedrock.embed.amazon_nova_transformation import (
        AmazonNovaEmbeddingConfig,
    )
    from litellm.llms.bedrock.embed.amazon_titan_g1_transformation import (
        AmazonTitanG1Config,
    )
    from litellm.llms.bedrock.embed.amazon_titan_multimodal_transformation import (
        AmazonTitanMultimodalEmbeddingG1Config,
    )
    from litellm.llms.bedrock.embed.amazon_titan_v2_transformation import (
        AmazonTitanV2Config,
    )
    from litellm.llms.bedrock.embed.cohere_transformation import (
        BedrockCohereEmbeddingConfig,
    )
    from litellm.llms.bedrock.embed.twelvelabs_marengo_transformation import (
        TwelveLabsMarengoEmbeddingConfig,
    )
    from litellm.llms.cohere.common_utils import CohereModelInfo
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from litellm.llms.custom_llm import CustomLLM
    from litellm.types.llms.anthropic import (
        ANTHROPIC_API_ONLY_HEADERS,
        AnthropicThinkingParam,
    )
    from litellm.types.llms.openai import (
        ChatCompletionDeltaToolCallChunk,
        ChatCompletionToolCallChunk,
        ChatCompletionToolCallFunctionChunk,
    )
    from litellm.types.rerank import RerankResponse
    from litellm.types.router import LiteLLM_Params

    executor: BoundedLoggingThreadPoolExecutor

from litellm.llms.base_llm.chat.transformation import BaseConfig
from litellm.llms.base_llm.completion.transformation import BaseTextCompletionConfig
from litellm.llms.base_llm.evals.transformation import BaseEvalsAPIConfig
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.base_llm.skills.transformation import BaseSkillsAPIConfig
from litellm.secret_managers.main import (
    API_KEY_OIDC_SECRET_PREFIXES,
    GOOGLE_OIDC_SECRET_PREFIX,
    OidcResolver,
    UnresolvableSecretReference,
    cached_oidc_token,
    get_secret,
    oidc_reference_kind,
    resolve_api_key_oidc_reference,
)

from ._logging import WarningLogger, is_debugging_on, verbose_logger
from .caching.caching import (
    AzureBlobCache,
    Cache,
    QdrantSemanticCache,
    RedisCache,
    RedisSemanticCache,
    S3Cache,
)
from .exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    BudgetExceededError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    MalformedRequestFieldError,
    MissingMessageRoleError,
    ModelNotMappedError,
    NotFoundError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    UnprocessableEntityError,
    UnsupportedParamsError,
)

if TYPE_CHECKING:
    from litellm import MockException
    from litellm.litellm_core_utils.reasoning_effort_strength import ReasoningEffortRounding
    from litellm.llms.claude_subscription_preference import SubscriptionWithApiKey

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2.hook_point_fields import ResultFields
from litellm.integrations.custom_logger_v2.legacy import (
    PROXY_REQUEST_KEYS,
    Admit,
    KwargsFields,
    hook_subscribers,
    kwargs_after,
    kwargs_patch,
    run_subscribers,
)
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.integrations.custom_logger_v2.outcomes import Abort, Patch

####### ENVIRONMENT VARIABLES ####################
# Adjust to your specific application needs / system capabilities.
sentry_sdk_instance: Final = None
capture_exception: Final = None
add_breadcrumb = None
posthog: Final = None
slack_app: Final = None
alerts_channel: Final = None
heliconeLogger: Final = None
athinaLogger: Final = None
promptLayerLogger: Final = None
langsmithLogger: Final = None
logfireLogger: Final = None
weightsBiasesLogger: Final = None
customLogger: Final = None
langFuseLogger: Final = None
openMeterLogger: Final = None
lagoLogger: Final = None
dataDogLogger: Final = None
prometheusLogger: Final = None
dynamoLogger: Final = None
s3Logger: Final = None
greenscaleLogger: Final = None
lunaryLogger: Final = None
aispendLogger: Final = None
callback_list: list[str] | None = []
user_logger_fn = None
additional_details: Final[dict[str, str] | None] = {}
local_cache: Final[dict[str, str] | None] = {}
last_fetched_at: Final = None
last_fetched_at_keys: Final = None
_OPAQUE_VALUE: Final = TypeAdapter(object)
######## Model Response #########################

# All liteLLM Model responses will be in this format, Follows the OpenAI Format
# https://docs.litellm.ai/docs/completion/output
# {
#   'choices': [
#      {
#         'finish_reason': 'stop',
#         'index': 0,
#         'message': {
#            'role': 'assistant',
#             'content': " I'm doing well, thank you for asking. I am Claude, an AI assistant created by Anthropic."
#         }
#       }
#     ],
#  'created': 1691429984.3852863,
#  'model': 'claude-instant-1',
#  'usage': {'prompt_tokens': 18, 'completion_tokens': 23, 'total_tokens': 41}
# }


############################################################
def print_verbose(
    print_statement: object,
    logger_only: bool = False,
    log_level: Literal["DEBUG", "INFO", "ERROR"] = "DEBUG",
):
    try:
        if log_level == "DEBUG":
            verbose_logger.debug(print_statement)
        elif log_level == "INFO":
            verbose_logger.info(print_statement)
        elif log_level == "ERROR":
            verbose_logger.error(print_statement)
        if litellm.set_verbose is True and logger_only is False:
            print(print_statement)  # noqa: T201
    except Exception:
        pass


def _print_verbose_is_active() -> bool:
    """Whether print_verbose would reach either of its two consumers, so a call site can skip
    building a payload nothing would read. _is_debugging_on() is not the same predicate: it reads
    litellm._logging.set_verbose, while print_verbose's print reads litellm.set_verbose, and
    assigning the documented litellm.set_verbose = True rebinds only the latter."""
    return litellm.set_verbose is True or verbose_logger.isEnabledFor(logging.DEBUG)


####### CLIENT ###################
# make it easy to log if completion/embedding runs succeeded or failed + see what happened | Non-Blocking
def custom_llm_setup():
    """
    Add custom_llm provider to provider list
    """
    for custom_llm in litellm.custom_provider_map:
        if custom_llm["provider"] not in litellm.provider_list:
            litellm.provider_list.append(custom_llm["provider"])

        if custom_llm["provider"] not in litellm._custom_providers:
            _warn_if_built_in_provider_shadows_custom_handler(custom_llm["provider"])
            litellm._custom_providers.append(custom_llm["provider"])


def _warn_if_built_in_provider_shadows_custom_handler(provider: str) -> None:
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    if provider not in LlmProvidersSet and not JSONProviderRegistry.exists(provider):
        return
    verbose_logger.warning(
        "custom_provider_map provider '%s' has the same name as a built-in LiteLLM provider, which handles "
        "'%s/' models instead of your custom_handler. Rename the provider and its models to use your handler",
        provider,
        provider,
    )


def add_custom_logger_callback_to_specific_event(callback: str, logging_event: Literal["success", "failure"]) -> None:
    """
    Add a custom logger callback to the specific event
    """
    from litellm import _custom_logger_compatible_callbacks_literal
    from litellm.litellm_core_utils.litellm_logging import (
        _init_custom_logger_compatible_class,
    )

    if callback not in litellm._known_custom_logger_compatible_callbacks:
        verbose_logger.debug(
            "Callback %s is not a valid custom logger compatible callback. Known list - %s",
            callback,
            litellm._known_custom_logger_compatible_callbacks,
        )
        return

    callback_class: Final = _init_custom_logger_compatible_class(
        cast(_custom_logger_compatible_callbacks_literal, callback),
        internal_usage_cache=None,
        llm_router=None,
    )

    if callback_class:
        register_custom_logger_for_event(callback, callback_class, logging_event)


def add_configured_callback_to_specific_event(callback: str, logging_event: Literal["success", "failure"]) -> None:
    from litellm.litellm_core_utils.litellm_logging import (
        init_custom_logger_compatible_class_at_startup,
    )

    callback_class: Final = init_custom_logger_compatible_class_at_startup(
        callback, internal_usage_cache=None, llm_router=None
    )
    if callback_class is not None:
        register_custom_logger_for_event(callback, callback_class, logging_event)


def register_custom_logger_for_event(
    callback: str, callback_class: CustomLogger, logging_event: Literal["success", "failure"]
) -> None:
    if logging_event == "success" and _custom_logger_class_exists_in_success_callbacks(callback_class) is False:
        litellm.logging_callback_manager.add_litellm_success_callback(callback_class)
        litellm.logging_callback_manager.add_litellm_async_success_callback(callback_class)
        if callback in litellm.success_callback:
            litellm.success_callback.remove(callback)  # remove the string from the callback list
        if callback in litellm._async_success_callback:
            litellm._async_success_callback.remove(callback)  # remove the string from the callback list
    elif logging_event == "failure" and _custom_logger_class_exists_in_failure_callbacks(callback_class) is False:
        litellm.logging_callback_manager.add_litellm_failure_callback(callback_class)
        litellm.logging_callback_manager.add_litellm_async_failure_callback(callback_class)
        if callback in litellm.failure_callback:
            litellm.failure_callback.remove(callback)  # remove the string from the callback list
        if callback in litellm._async_failure_callback:
            litellm._async_failure_callback.remove(callback)  # remove the string from the callback list


_add_custom_logger_callback_to_specific_event = add_custom_logger_callback_to_specific_event


def _custom_logger_class_exists_in_success_callbacks(
    callback_class: CustomLogger,
) -> bool:
    """
    Returns True if an instance of the custom logger exists in litellm.success_callback or litellm._async_success_callback

    e.g if `LangfusePromptManagement` is passed in, it will return True if an instance of `LangfusePromptManagement` exists in litellm.success_callback or litellm._async_success_callback

    Prevents double adding a custom logger callback to the litellm callbacks

    Matches on the exact class and callback name; an instance of a subclass does not count as registered
    """
    return any(
        _is_same_registered_custom_logger(cb, callback_class)
        for cb in litellm.success_callback + litellm._async_success_callback
    )


def _custom_logger_class_exists_in_failure_callbacks(
    callback_class: CustomLogger,
) -> bool:
    """
    Returns True if an instance of the custom logger exists in litellm.failure_callback or litellm._async_failure_callback

    e.g if `LangfusePromptManagement` is passed in, it will return True if an instance of `LangfusePromptManagement` exists in litellm.failure_callback or litellm._async_failure_callback

    Prevents double adding a custom logger callback to the litellm callbacks

    Matches on the exact class and callback name; an instance of a subclass does not count as registered
    """
    return any(
        _is_same_registered_custom_logger(cb, callback_class)
        for cb in litellm.failure_callback + litellm._async_failure_callback
    )


def _is_same_registered_custom_logger(existing: object, callback_class: CustomLogger) -> bool:
    """
    One logger class can serve several callback names (every OTel v2 preset such as
    ``otel`` and ``arize`` is an ``OpenTelemetryV2``), so a registered ``otel`` logger
    must not count as an already registered ``arize`` logger
    """
    return type(existing) is type(callback_class) and getattr(existing, "callback_name", None) == getattr(
        callback_class, "callback_name", None
    )


def _same_v2_callback(existing: object, callback: object) -> bool:
    return (
        isinstance(existing, CustomLoggerV2)
        and isinstance(callback, CustomLoggerV2)
        and litellm.logging_callback_manager.get_custom_logger_key(existing)
        == litellm.logging_callback_manager.get_custom_logger_key(callback)
    )


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


def _metadata_field(metadata: object, key: str) -> object:
    return require_attributes(metadata, _SupportsGet, "get").get(key) if metadata else None


def get_request_guardrails(kwargs: Mapping[str, object]) -> object:
    """
    Get the request guardrails from the kwargs
    """
    requester_metadata: Final = _metadata_field(kwargs.get("metadata"), "requester_metadata")
    return _metadata_field(requester_metadata, "guardrails") or []


def get_applied_guardrails(kwargs: dict[str, object]) -> list[str]:
    """
    - Add 'default_on' guardrails to the list
    - Add request guardrails to the list
    """

    request_guardrails: Final = get_request_guardrails(kwargs)
    applied_guardrails: Final[list[str]] = []
    CustomGuardrail: Final = _get_cached_custom_guardrail()
    for callback in litellm.callbacks:
        if callback is not None and isinstance(callback, CustomGuardrail):
            if callback.guardrail_name is not None:
                if callback.default_on is True or json_contains(request_guardrails, callback.guardrail_name):
                    applied_guardrails.append(callback.guardrail_name)

    return applied_guardrails


def _named_credential_values(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    stored: Final = _stored_credential_values(kwargs)
    if stored is None:
        verbose_logger.warning(
            "litellm_credential_name=%s matched none of the %d loaded credentials; the request runs without it",
            kwargs.get("litellm_credential_name"),
            len(litellm.credential_list),
        )
        return MappingProxyType({})
    return MappingProxyType({key: copy.deepcopy(value) for key, value in stored.items()})


def _stored_credential_values(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    # Access CredentialAccessor via module to trigger lazy loading if needed
    credential_accessor: Final[type[CredentialAccessor]] = litellm_utils.CredentialAccessor

    credential_name: Final = kwargs.get("litellm_credential_name")
    if not isinstance(credential_name, str) or not credential_name:
        return MappingProxyType({})
    credential: Final = credential_accessor.find_credential(credential_name)
    if credential is None:
        from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider

        model: Final = kwargs.get("model")
        provider: Final = kwargs.get("custom_llm_provider") or inferred_provider(
            model if isinstance(model, str) else None
        )
        if provider == "anthropic":
            raise BadRequestError(
                message="The named Anthropic credential is unavailable.",
                model=model if isinstance(model, str) else None,
                llm_provider="anthropic",
            )
        return None
    mode: Final = credential.credential_values.get("anthropic_auth_type")
    if credential.credential_values == {"anthropic_auth_type": "claude_code_per_user"}:
        raise BadRequestError(
            message="This personal connection requires the local Claude Code client. Use lite claude --user-connection.",
            model=None,
            llm_provider="anthropic",
        )
    if (
        "claude_subscription" in (mode, kwargs.get("anthropic_auth_type"))
        and kwargs.get("anthropic_auth_type", mode) != mode
    ):
        raise BadRequestError(
            message="The Anthropic auth type must match the named credential.", model=None, llm_provider="anthropic"
        )
    # Resolve only the saved subscription's explicit environment reference.
    values: Final = credential_api_key_secret_reference(credential.credential_values)
    token: Final = values.get("api_key")
    resolved: Final = (
        {**values, "api_key": os.environ.get(token.removeprefix("os.environ/"))}
        if mode == "claude_subscription" and isinstance(token, str) and token.startswith("os.environ/")
        else values
    )
    return MappingProxyType(
        {
            key: value
            for key, value in resolved.items()
            if is_blank_credential(kwargs.get(key)) and key != "github_copilot_app_private_key"
        }
    )


async def aresolve_api_key_secret_reference(
    api_key: str | None,
    model: object,
    llm_provider: object,
    upstream: Mapping[str, object],
    call_type: str | None = None,
) -> str | None:
    if not isinstance(api_key, AdminApiKeySecretReference):
        return api_key
    return await _resolved_off_the_event_loop(
        partial(_secret_behind_api_key_reference, api_key, model, llm_provider, upstream, call_type=call_type),
        api_key,
    )


def resolve_api_key_secret_reference_without_fetch(
    api_key: str | None, model: object, llm_provider: object, upstream: Mapping[str, object]
) -> str | None:
    if not isinstance(api_key, AdminApiKeySecretReference):
        return api_key
    return _secret_behind_api_key_reference(
        api_key, model, llm_provider, upstream, resolve_oidc=_resolved_without_a_google_fetch
    )


def _resolved_without_a_google_fetch(reference: str) -> str | UnresolvableSecretReference:
    if not reference.startswith(GOOGLE_OIDC_SECRET_PREFIX):
        return resolve_api_key_oidc_reference(reference)
    return cached_oidc_token(reference) or UnresolvableSecretReference(
        kind=oidc_reference_kind(reference), reason="no Google ID token has been fetched yet", retryable=True
    )


_OIDC_TOKEN_FETCH_EXECUTOR: Final = ThreadPoolExecutor(thread_name_prefix="litellm-oidc-token-fetch")
_PASS_THROUGH_CALL_TYPES: Final = frozenset(
    {CallTypes.allm_passthrough_route.value, CallTypes.llm_passthrough_route.value}
)
_Resolved = TypeVar("_Resolved")


async def _resolved_off_the_event_loop(resolve: Callable[[OidcResolver], _Resolved], api_key: object) -> _Resolved:
    if not isinstance(api_key, AdminApiKeySecretReference) or not api_key.startswith(GOOGLE_OIDC_SECRET_PREFIX):
        return resolve(resolve_api_key_oidc_reference)
    match cached_oidc_token(api_key):
        case str() as token:
            return resolve(lambda _reference: token)
        case None:
            _raise_if_the_reference_may_not_be_used(resolve)
            fetched: Final = await asyncio.shield(
                _google_token_fetch(asyncio.get_running_loop(), api_key).start_or_join()
            )
            return resolve(lambda _reference: fetched)


def _raise_if_the_reference_may_not_be_used(resolve: Callable[[OidcResolver], object]) -> None:
    _ = resolve(lambda _reference: "")


@dataclass(slots=True)
class _GoogleTokenFetch:
    reference: str
    in_flight: asyncio.Future[str | UnresolvableSecretReference] | None = None

    def start_or_join(self) -> asyncio.Future[str | UnresolvableSecretReference]:
        if self.in_flight is not None and not self.in_flight.done():
            return self.in_flight
        caller_context: Final = contextvars.copy_context()
        fetch: Final = asyncio.get_running_loop().run_in_executor(
            _OIDC_TOKEN_FETCH_EXECUTOR, lambda: caller_context.run(resolve_api_key_oidc_reference, self.reference)
        )
        fetch.add_done_callback(self._land)
        self.in_flight = fetch
        return fetch

    def _land(self, fetch: asyncio.Future[str | UnresolvableSecretReference]) -> None:
        if self.in_flight is fetch:
            self.in_flight = None


@lru_cache(maxsize=256)
def _google_token_fetch(loop: asyncio.AbstractEventLoop, reference: str) -> _GoogleTokenFetch:
    return _GoogleTokenFetch(reference)


def _secret_behind_api_key_reference(
    reference: AdminApiKeySecretReference,
    model: object,
    llm_provider: object,
    upstream: Mapping[str, object],
    resolve_oidc: OidcResolver = resolve_api_key_oidc_reference,
    call_type: str | None = None,
) -> str:
    if not reference.may_reach(upstream):
        raise _secret_reference_error(_unreachable_upstream_message(reference), llm_provider=llm_provider, model=model)
    if not reference.startswith(API_KEY_OIDC_SECRET_PREFIXES):
        raise _secret_reference_error(
            f"api_key is an {oidc_reference_kind(reference)} secret reference, a kind api_key does not support. "
            "Use oidc/file/<absolute path>, oidc/env/<VARIABLE_NAME> or oidc/google/<audience>.",
            llm_provider=llm_provider,
            model=model,
        )
    if call_type in _PASS_THROUGH_CALL_TYPES and reference.startswith(GOOGLE_OIDC_SECRET_PREFIX):
        raise _secret_reference_error(
            "api_key oidc/google secret reference could not be resolved: pass-through routes do not fetch Google ID "
            "tokens. Use a static key, oidc/file/<absolute path> or oidc/env/<VARIABLE_NAME>.",
            llm_provider=llm_provider,
            model=model,
        )
    match resolve_oidc(reference):
        case UnresolvableSecretReference(kind=kind, reason=reason, retryable=True):
            raise ServiceUnavailableError(
                message=f"api_key {kind} secret reference could not be resolved: {reason}",
                llm_provider=llm_provider,
                model=model,
            )
        case UnresolvableSecretReference(kind=kind, reason=reason):
            raise _secret_reference_error(
                f"api_key {kind} secret reference could not be resolved: {reason}",
                llm_provider=llm_provider,
                model=model,
            )
        case str() as secret:
            return secret


def _secret_reference_error(message: str, llm_provider: object, model: object) -> AuthenticationError:
    return AuthenticationError(message=message, llm_provider=llm_provider, model=model)


def _unreachable_upstream_message(reference: AdminApiKeySecretReference) -> str:
    if isinstance(reference, CredentialApiKeySecretReference):
        return (
            "The api_key secret reference comes from a stored credential, so LiteLLM sends it only to "
            "that credential's own api_base. Set this api_base on the credential, or give this model its own "
            "credential."
        )
    return (
        "The api_key secret reference goes only to the host its deployment configures, and this call "
        "points at another one. Send your own api_key with that host."
    )


def with_named_credential(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {**kwargs, **_named_credential_values(kwargs)}


def load_credentials_from_list(
    kwargs: dict[str, object], call_type: str | None = None, model: str | None = None
) -> None:
    """
    Updates kwargs with the credentials if credential_name in kwarg, then swaps an admin-configured oidc/ api_key
    reference for the secret it points to, read now so a rotated token is used on the next call, then swaps in an
    OpenAI OAuth client credentials bearer when the deployment asks for one
    """
    kwargs.update(_sync_named_credential_updates(kwargs, call_type))
    kwargs.update(_openai_oauth_updates(kwargs, model))


def load_named_call_credentials(
    kwargs: dict[str, object],  # mutable-ok: filled in place, as load_credentials_from_list fills it
    call_params: Mapping[str, object],
    call_type: str | None = None,
) -> Mapping[str, object]:
    credentials: Final = {**kwargs, **call_params}
    load_credentials_from_list(credentials, call_type)
    kwargs.update({name: value for name, value in credentials.items() if name not in call_params})
    return MappingProxyType({name: credentials[name] for name in call_params})


def _sync_named_credential_updates(kwargs: Mapping[str, object], call_type: str | None) -> Mapping[str, object]:
    return _credential_updates(kwargs, _named_credential_values(kwargs), call_type=call_type)


def _sync_call_oauth_credential_updates(
    function: Callable[..., object], args: tuple[object, ...], kwargs: Mapping[str, object], call_type: str
) -> Mapping[str, object]:
    view: Final = _call_oauth_view(function, args, kwargs, call_type)
    return MappingProxyType({}) if view is None else _openai_oauth_updates(view, _call_model(function, args, kwargs))


async def _call_oauth_credential_updates(
    function: Callable[..., object], args: tuple[object, ...], kwargs: Mapping[str, object], call_type: str
) -> Mapping[str, object]:
    view: Final = _call_oauth_view(function, args, kwargs, call_type)
    if view is None:
        return MappingProxyType({})
    return await _aopenai_oauth_updates(view, _call_model(function, args, kwargs))


def _call_oauth_view(
    function: Callable[..., object], args: tuple[object, ...], kwargs: Mapping[str, object], call_type: str
) -> Mapping[str, object] | None:
    if kwargs.get("oauth_client_credentials") is not True or _mints_in_a_later_call(function, kwargs, call_type):
        return None
    provider: Final = _call_argument(function, args, kwargs, "custom_llm_provider")
    return kwargs if provider is None else {**kwargs, "custom_llm_provider": provider}


def _mints_in_a_later_call(function: Callable[..., object], kwargs: Mapping[str, object], call_type: str) -> bool:
    mock_rule: Final = _MOCK_SERVING_ROUTES.get(f"{function.__module__}.{function.__name__}")
    return (mock_rule is not None and mock_rule(kwargs)) or (
        call_type in _CALL_TYPES_WITH_FALLBACK_ATTEMPTS and uses_fallbacks(kwargs)
    )


def _mocks_a_completion(kwargs: Mapping[str, object]) -> bool:
    return should_run_mock_completion(
        kwargs.get("mock_response"), kwargs.get("mock_tool_calls"), kwargs.get("mock_timeout")
    )


def _carries_a_mock(kwargs: Mapping[str, object]) -> bool:
    return kwargs.get("mock_response") is not None


def _carries_a_text_mock(kwargs: Mapping[str, object]) -> bool:
    mock_response: Final = kwargs.get("mock_response")
    return isinstance(mock_response, str) and bool(mock_response)


def _carries_a_mapping_mock(kwargs: Mapping[str, object]) -> bool:
    mock_response: Final = kwargs.get("mock_response")
    return isinstance(mock_response, dict) and mock_response != {}


def _carries_a_search_mock(kwargs: Mapping[str, object]) -> bool:
    mock_response: Final = kwargs.get("mock_response")
    return (isinstance(mock_response, str) and mock_response != "") or (
        isinstance(mock_response, list) and mock_response != []
    )


def _sync_and_async_routes(module: str, names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{module}.{prefix}{name}" for prefix, name in itertools.product(("", "a"), names))


_MOCK_SERVING_ROUTES: Final[Mapping[str, Callable[[Mapping[str, object]], bool]]] = MappingProxyType(
    {
        **dict.fromkeys(
            (
                "litellm.main.completion",
                "litellm.main.acompletion",
                "litellm.main.text_completion",
                "litellm.main.atext_completion",
            ),
            _mocks_a_completion,
        ),
        **dict.fromkeys(
            (
                "litellm.main.embedding",
                "litellm.main.aembedding",
                "litellm.images.main.image_generation",
                "litellm.images.main.aimage_generation",
                "litellm.containers.endpoint_factory.endpoint_func",
                "litellm.containers.endpoint_factory.async_endpoint_func",
                *_sync_and_async_routes(
                    "litellm.videos.main",
                    (
                        "video_generation",
                        "video_remix",
                        "video_list",
                        "video_status",
                        "video_create_character",
                        "video_get_character",
                        "video_edit",
                        "video_extension",
                    ),
                ),
                *_sync_and_async_routes(
                    "litellm.containers.main",
                    (
                        "create_container",
                        "list_containers",
                        "retrieve_container",
                        "delete_container",
                        "list_container_files",
                        "upload_container_file",
                    ),
                ),
            ),
            _carries_a_mock,
        ),
        **dict.fromkeys(
            (
                "litellm.responses.main.responses",
                "litellm.responses.main.aresponses",
                "litellm.llms.anthropic.messages.native.handler.anthropic_messages",
                "litellm.google_genai.main.generate_content",
                "litellm.google_genai.main.agenerate_content",
            ),
            _carries_a_text_mock,
        ),
        **dict.fromkeys(
            ("litellm.vector_stores.main.create", "litellm.vector_stores.main.acreate"), _carries_a_mapping_mock
        ),
        **dict.fromkeys(
            ("litellm.vector_stores.main.search", "litellm.vector_stores.main.asearch"), _carries_a_search_mock
        ),
    }
)
_POSITIONAL_PARAMETER_KINDS: Final = frozenset(
    {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
)


@dataclass(frozen=True, slots=True)
class _CallSignature:
    names: frozenset[str]
    positions: Mapping[str, int]
    defaults: Mapping[str, object]
    takes_positional_varargs: bool


def _parameter_default(parameter: inspect.Parameter) -> object:
    default: Final[object] = parameter.default  # pyright: ignore[reportAny]  # inspect.Parameter.default is stubbed as Any
    return default


@lru_cache(maxsize=None)
def _call_signature(function: Callable[..., object]) -> _CallSignature:
    parameters: Final = tuple(inspect.signature(function).parameters.values())
    return _CallSignature(
        names=frozenset(parameter.name for parameter in parameters),
        positions=MappingProxyType(
            {
                parameter.name: index
                for index, parameter in enumerate(parameters)
                if parameter.kind in _POSITIONAL_PARAMETER_KINDS
            }
        ),
        defaults=MappingProxyType({parameter.name: _parameter_default(parameter) for parameter in parameters}),
        takes_positional_varargs=any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters),
    )


def _call_argument(
    function: Callable[..., object], args: tuple[object, ...], kwargs: Mapping[str, object], name: str
) -> str | None:
    signature: Final = _call_signature(function)
    position: Final = signature.positions.get(name)
    passed: Final = kwargs.get(name, args[position] if position is not None and position < len(args) else None)
    resolved: Final = signature.defaults.get(name) if passed is None else passed
    return resolved if isinstance(resolved, str) else None


def _call_model(function: Callable[..., object], args: tuple[object, ...], kwargs: Mapping[str, object]) -> str | None:
    signature: Final = _call_signature(function)
    if "model" in signature.names or kwargs.get("model") is not None:
        return _call_argument(function, args, kwargs, "model")
    return args[0] if signature.takes_positional_varargs and args and isinstance(args[0], str) else None


def _openai_oauth_updates(kwargs: Mapping[str, object], model: str | None) -> Mapping[str, object]:
    from litellm.llms.openai.oauth_client_credentials import openai_oauth_credential_updates

    return openai_oauth_credential_updates(kwargs, model)


async def _aopenai_oauth_updates(kwargs: Mapping[str, object], model: str | None) -> Mapping[str, object]:
    from litellm.llms.openai.oauth_client_credentials import aopenai_oauth_credential_updates

    return await aopenai_oauth_credential_updates(kwargs, model)


def resolved_api_key_update(kwargs: Mapping[str, object], call_type: str | None = None) -> Mapping[str, object]:
    credential_values: Final = _stored_credential_values(kwargs) or {}
    return _api_key_update(_secret_for_api_key(kwargs, credential_values, call_type=call_type), credential_values)


async def aresolved_api_key_update(kwargs: Mapping[str, object], call_type: str | None = None) -> Mapping[str, object]:
    credential_values: Final = _stored_credential_values(kwargs) or {}
    secret: Final = await _resolved_off_the_event_loop(
        partial(_secret_for_api_key, kwargs, credential_values, call_type=call_type),
        _api_key_after_credentials(kwargs, credential_values),
    )
    return _api_key_update(secret, credential_values)


def _api_key_update(secret: str | None, credential_values: Mapping[str, object]) -> Mapping[str, object]:
    if secret is None:
        return MappingProxyType({})
    checked_upstream: Final = {
        key: credential_values[key] for key in API_KEY_UPSTREAM_PARAMS if key in credential_values
    }
    return MappingProxyType({**checked_upstream, "api_key": secret})


async def acredential_updates(
    kwargs: Mapping[str, object], call_type: str | None = None, model: str | None = None
) -> Mapping[str, object]:
    updates: Final = await _named_credential_updates(kwargs, call_type)
    oauth_updates: Final = await _aopenai_oauth_updates({**kwargs, **updates} if updates else kwargs, model)
    return MappingProxyType({**updates, **oauth_updates}) if oauth_updates else updates


async def _named_credential_updates(kwargs: Mapping[str, object], call_type: str | None) -> Mapping[str, object]:
    credential_values: Final = _named_credential_values(kwargs)
    return await _resolved_off_the_event_loop(
        partial(_credential_updates, kwargs, credential_values, call_type=call_type),
        _api_key_after_credentials(kwargs, credential_values),
    )


def _api_key_after_credentials(kwargs: Mapping[str, object], credential_values: Mapping[str, object]) -> object:
    return credential_values["api_key"] if "api_key" in credential_values else kwargs.get("api_key")


def _credential_updates(
    kwargs: Mapping[str, object],
    credential_values: Mapping[str, object],
    resolve_oidc: OidcResolver = resolve_api_key_oidc_reference,
    call_type: str | None = None,
) -> Mapping[str, object]:
    secret: Final = _secret_for_api_key(kwargs, credential_values, resolve_oidc, call_type)
    return credential_values if secret is None else MappingProxyType({**credential_values, "api_key": secret})


def _secret_for_api_key(
    kwargs: Mapping[str, object],
    credential_values: Mapping[str, object],
    resolve_oidc: OidcResolver = resolve_api_key_oidc_reference,
    call_type: str | None = None,
) -> str | None:
    api_key: Final = _api_key_after_credentials(kwargs, credential_values)
    if not isinstance(api_key, AdminApiKeySecretReference):
        return None
    return _secret_behind_api_key_reference(
        api_key,
        resolve_oidc=resolve_oidc,
        call_type=call_type,
        model=kwargs.get("model"),
        llm_provider=kwargs.get("custom_llm_provider"),
        upstream=MappingProxyType(
            {
                "model": kwargs.get("model"),
                **{
                    key: credential_values[key] if key in credential_values else kwargs.get(key)
                    for key in API_KEY_UPSTREAM_PARAMS
                },
            }
        ),
    )


def get_dynamic_callbacks(
    dynamic_callbacks: list[str | Callable[..., object] | CustomLogger] | None,
) -> list[str | Callable[..., object] | CustomLogger]:
    returned_callbacks: Final = litellm.callbacks.copy()
    if dynamic_callbacks:
        returned_callbacks.extend(dynamic_callbacks)
    return returned_callbacks


def _is_gemini_model(model: str | None, custom_llm_provider: str | None) -> bool:
    """
    Check if the target model is a Gemini or Vertex AI Gemini model.
    """
    if custom_llm_provider in ["gemini", "vertex_ai", "vertex_ai_beta"]:
        # For vertex_ai, check if it's actually a Gemini model
        if custom_llm_provider in ["vertex_ai", "vertex_ai_beta"]:
            return model is not None and "gemini" in model.lower()
        return True

    # Check if model name contains gemini
    return model is not None and "gemini" in model.lower()


def is_gemini_tts_model(model: str) -> bool:
    model_name: Final = model.lower()
    return "gemini" in model_name and "tts" in model_name


_ASYNC_CALL_FLAGS: Final = (
    "aembedding",
    "atext_completion",
    "acompletion",
    "aimg_generation",
    "atranscription",
    "arerank",
    "_arealtime",
)
_THOUGHT_SIGNATURE_CALL_TYPES: Final = frozenset(
    {CallTypes.completion.value, CallTypes.acompletion.value, CallTypes.anthropic_messages.value}
)
_MESSAGE_FIELDS: Final = TypeAdapter(Mapping[str, object])
_OBJECT_SEQUENCE: Final = TypeAdapter(Sequence[object])
_OBJECT_ITERABLE: Final = TypeAdapter(Iterable[object])


class _ToolCallIdRef(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    id: str | None = None


class _MessageToolCallIds(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    tool_call_id: str | None = None
    tool_calls: tuple[_ToolCallIdRef, ...] | None = None


def _tool_call_ids(message: object) -> tuple[str | None, ...]:
    if isinstance(message, Mapping) and (
        message.keys().isdisjoint(("tool_calls", "tool_call_id"))
        or not isinstance(message.get("tool_calls"), list | tuple | None)
    ):
        return ()
    try:
        refs: Final = _MessageToolCallIds.model_validate(message)
    except ValidationError:
        return ()
    return (refs.tool_call_id, *(call.id for call in refs.tool_calls or ()))


def _fields(value: object) -> Mapping[str, object] | None:
    try:
        return _MESSAGE_FIELDS.validate_python(value.model_dump() if isinstance(value, BaseModel) else value)
    except ValidationError:
        return None


def _unsigned(value: object, separator: str) -> object:
    return value.split(separator, 1)[0] if isinstance(value, str) else value


def _unsigned_tool_call(call: object, separator: str) -> object:
    fields: Final = _fields(call)
    if fields is None:
        return call
    return {key: _unsigned(value, separator) if key == "id" else value for key, value in fields.items()}


def _materialized(value: object) -> object:
    return tuple(_OBJECT_ITERABLE.validate_python(value)) if isinstance(value, Iterator) else value


def _unsigned_tool_calls(value: object, separator: str) -> object:
    try:
        calls: Final = _OBJECT_SEQUENCE.validate_python(_materialized(value), strict=True)
    except ValidationError:
        return value
    return [_unsigned_tool_call(call, separator) for call in calls]


def _unsigned_message_field(role: object, key: str, value: object, separator: str) -> object:
    if role == "assistant" and key == "tool_calls":
        return _unsigned_tool_calls(value, separator)
    if role == "tool" and key == "tool_call_id":
        return _unsigned(value, separator)
    return value


def _unsigned_message(message: object, separator: str) -> object:
    fields: Final = _fields(message)
    if fields is None:
        return message
    role: Final = fields.get("role")
    return {key: _unsigned_message_field(role, key, value, separator) for key, value in fields.items()}


def _target_provider(model: str, declared: object) -> str | None:
    if isinstance(declared, str) and declared:
        return declared
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        return resolve_model_and_provider_for_metadata(model=model)[1]
    except Exception:
        return None


def _keeps_thought_signatures(model: str, provider: str | None, base_model: object, model_group: object) -> bool:
    if _is_gemini_model(model, provider):
        return True
    if provider == "litellm_proxy":
        return isinstance(model_group, str) and _is_gemini_model(model_group, None)
    if provider not in ("vertex_ai", "vertex_ai_beta"):
        return False
    from litellm.llms.vertex_ai.common_utils import uses_vertex_gemini_api

    return uses_vertex_gemini_api(model.removeprefix(f"{provider}/"), {"base_model": base_model})


def _deployment_base_model(base_model: object, model_info: object) -> object:
    return base_model or (_fields(model_info) or {}).get("base_model")


def messages_without_foreign_thought_signatures(
    call_type: str,
    model: object,
    messages: object,
    custom_llm_provider: object,
    *,
    base_model: object = None,
    model_group: object = None,
) -> Sequence[object] | None:
    """Messages with Gemini thought signatures cut from tool call ids, or None when the call's target keeps them.

    Must run per LLM call with the deployment's model, never on the proxy's alias before routing."""
    from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR

    if call_type not in _THOUGHT_SIGNATURE_CALL_TYPES or not isinstance(model, str):
        return None
    try:
        message_list: Final = _OBJECT_SEQUENCE.validate_python(messages, strict=True)
    except ValidationError:
        return None
    signed: Final = any(
        tool_call_id is not None and THOUGHT_SIGNATURE_SEPARATOR in tool_call_id
        for tool_call_id in itertools.chain.from_iterable(map(_tool_call_ids, message_list))
    )
    if not signed or _keeps_thought_signatures(
        model, _target_provider(model, custom_llm_provider), base_model, model_group
    ):
        return None
    verbose_logger.debug("Removing thought signatures from tool call IDs for non-Gemini model %s", model)
    return [_unsigned_message(message, THOUGHT_SIGNATURE_SEPARATOR) for message in message_list]


def _deployment_model_group(model_info: object, litellm_metadata: object, metadata: object) -> object:
    return (
        (_fields(model_info) or {}).get("team_public_model_name")
        or (_fields(litellm_metadata) or {}).get("deployment_model_name")
        or (_fields(metadata) or {}).get("deployment_model_name")
    )


def _signature_free_call_messages(call_type: str, model: object, call_kwargs: object) -> Sequence[object] | None:
    if call_type not in _THOUGHT_SIGNATURE_CALL_TYPES:
        return None
    call_settings: Final = _fields(call_kwargs) or {}
    return messages_without_foreign_thought_signatures(
        call_type,
        model,
        call_settings.get("messages"),
        call_settings.get("custom_llm_provider"),
        base_model=_deployment_base_model(call_settings.get("base_model"), call_settings.get("model_info")),
        model_group=_deployment_model_group(
            call_settings.get("model_info"), call_settings.get("litellm_metadata"), call_settings.get("metadata")
        ),
    )


_THOUGHT_SIGNED_RESPONSES_ITEM_KEYS: Final = frozenset({"id", "call_id"})
_ResponsesInputT = TypeVar("_ResponsesInputT")


def _responses_item_fields(item: object) -> Mapping[str, object] | None:
    return _fields(item.model_dump(exclude_none=True) if isinstance(item, BaseModel) else item)


def _is_thought_signed(fields: Mapping[str, object], provider_fields: Mapping[str, object], separator: str) -> bool:
    return "thought_signature" in provider_fields or any(
        isinstance(value, str) and separator in value
        for key, value in fields.items()
        if key in _THOUGHT_SIGNED_RESPONSES_ITEM_KEYS
    )


def _unsigned_responses_item(item: object, separator: str) -> object:
    fields: Final = _responses_item_fields(item)
    if fields is None:
        return item
    provider_fields: Final = _fields(fields.get("provider_specific_fields")) or {}
    if not _is_thought_signed(fields, provider_fields, separator):
        return item
    return {
        key: _unsigned(value, separator) if key in _THOUGHT_SIGNED_RESPONSES_ITEM_KEYS else value
        for key, value in fields.items()
        if key != "provider_specific_fields"
    }


def responses_input_without_foreign_thought_signatures(
    request_input: _ResponsesInputT, model: str, custom_llm_provider: str | None
) -> _ResponsesInputT:
    """Builds new items, so a fallback to a Gemini deployment still replays the caller's signed ids.

    A litellm_proxy target keeps them, since the LiteLLM behind it strips them for the deployment it routes to."""
    from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR

    if custom_llm_provider == "litellm_proxy" or _is_gemini_model(model, custom_llm_provider):
        return request_input
    try:
        items: Final = _OBJECT_SEQUENCE.validate_python(request_input, strict=True)
    except ValidationError:
        return request_input
    unsigned_items: Final = [_unsigned_responses_item(item, THOUGHT_SIGNATURE_SEPARATOR) for item in items]
    return cast(  # cast-ok: each item keeps its shape, minus its Gemini thought signature
        _ResponsesInputT, unsigned_items
    )


def _restore_correlation_context_if_supported(logging_obj: object) -> None:
    """Call logging_obj._restore_correlation_context() if it's actually there.

    Some call sites (tests, narrow unit paths) inject a minimal stand-in
    object as litellm_logging_obj instead of a real Logging instance - this
    method is new plumbing specific to request_correlation_in_logs, not part
    of any pre-existing stand-in's expected interface. `object` (not `Any`)
    is deliberate: the getattr() below is exactly how this stays type-safe
    while still tolerating a stand-in that lacks the method.
    """
    restore: Final = getattr(logging_obj, "_restore_correlation_context", None)
    if restore is not None:
        restore()


def _is_streaming_response_for_correlation(result: object) -> bool:
    """True if `result` is a lazy stream wrapper rather than an already-complete response.

    Only wrapper_async() consults this - it must NOT restore the originating
    Task's trace_id/session_id as soon as a streaming call returns this: the
    caller is about to iterate it over however many subsequent lines of their
    own code, and those log lines should still show this call's ids, not the
    pre-call ones. This is safe specifically because each async call already
    runs in its own asyncio Task with its own copy of the contextvars, so
    leaving it "open" can only affect that one Task, never a different,
    unrelated future request - Tasks, unlike a thread pool's worker threads,
    are never recycled across requests. The corresponding terminal handler
    (async_success_handler, dispatched once the full stream is actually
    assembled) is what restores it once streaming genuinely finishes.

    wrapper() (the sync path) does NOT consult this at all: sync calls pass
    supports_correlation_logging=False into function_setup()/Logging(), so
    they never stamp trace_id/session_id in the first place - a plain OS
    thread has no per-call isolation the way an asyncio Task does, and a
    thread pool's worker threads *are* recycled across unrelated requests, so
    stamping ids there without a safe restore mechanism could permanently
    misattribute a later, unrelated request's logs. Full sync support is
    deferred to a follow-up PR with its own restore mechanism; see
    Logging.__init__'s supports_correlation_logging parameter.

    Genuinely circular otherwise: utils.py -> streaming_handler.py ->
    redact_messages.py -> llms/vertex_ai/common_utils.py -> utils.py, which
    needs names (supports_response_schema, etc.) this module hasn't finished
    defining yet at that point in its own top-to-bottom execution.
    """
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    return isinstance(result, CustomStreamWrapper)


def _returns_requested_stream(kwargs: dict[str, object], call_type: CallTypes | str, result: object) -> bool:
    if call_type in (CallTypes.transcription, CallTypes.atranscription):
        return isinstance(result, (openai.Stream, openai.AsyncStream))
    if call_type in _IMAGE_STREAMING_CALL_TYPES:
        from litellm.images.streaming import AsyncImageStream, ImageStream

        return isinstance(result, (ImageStream, AsyncImageStream))
    return _is_streaming_request(kwargs=kwargs, call_type=call_type)


def _transcription_runs_unstreamed(
    call_type: str, requested_kwargs: Mapping[str, object], call_kwargs: Mapping[str, object]
) -> bool:
    from litellm.litellm_core_utils.audio_utils.transcription_streaming import transcription_stream_requested

    return (
        call_type == CallTypes.atranscription.value
        and transcription_stream_requested(requested_kwargs.get("stream"))
        and call_kwargs.get("stream") is False
    )


def _guardrail_view_of_requested_stream(call_kwargs: Mapping[str, object]) -> dict[str, object]:
    from litellm.integrations.custom_guardrail import guardrail_request_data_with_streaming

    return guardrail_request_data_with_streaming(call_kwargs, is_streaming=True)


def _replayed_when_run_unstreamed(result: object, runs_unstreamed: bool) -> object:
    from litellm.litellm_core_utils.audio_utils.transcription_streaming import GuardedTranscriptionReplay

    if not runs_unstreamed or not isinstance(result, TranscriptionResponse):
        return result
    return GuardedTranscriptionReplay(result)


def _cached_text_completion_stream(result: object, call_type: str, kwargs: Mapping[str, object]) -> object:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    if call_type != CallTypes.atext_completion.value or not isinstance(result, CustomStreamWrapper):
        return result
    return TextCompletionStreamWrapper(
        completion_stream=result,
        cached_stream=result,
        custom_llm_provider=result.custom_llm_provider,
        model=kwargs.get("model"),
        stream_options=as_str_mapping(kwargs.get("stream_options")),
        usage_injected_by_proxy=kwargs.get("_litellm_strip_stream_usage") is True,
    )


def _is_converted_stream_result(result: object) -> bool:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    return isinstance(result, (CustomStreamWrapper, BaseResponsesAPIStreamingIterator))


async def _run_success_deployment_hook_on_converted_chat_stream(
    result: object, request_data: dict[str, object], call_type: str
) -> None:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.base_llm.base_model_iterator import MockResponseIterator

    if not isinstance(result, CustomStreamWrapper):
        return
    completion_stream: Final = result.completion_stream
    if not isinstance(completion_stream, MockResponseIterator):
        return
    call_type_enum: Final = _CALL_TYPE_ENUM_MAP.get(call_type)
    if call_type_enum is None:
        return
    hooked: Final = await async_post_call_success_deployment_hook(
        request_data=request_data,
        response=completion_stream.model_response,
        call_type=call_type_enum,
    )
    if not isinstance(hooked, ModelResponse) or hooked is completion_stream.model_response:
        return
    result.completion_stream = MockResponseIterator(  # rebind-ok: a new wrapper would drop headers and fire __del__
        model_response=hooked, json_mode=completion_stream.json_mode
    )


@runtime_checkable
class _NamedFile(Protocol):
    @property
    def name(self) -> object: ...


class _LoggingClassGetter(Protocol):
    def __call__(self) -> type[LiteLLMLoggingObject]: ...


class _ResponseMetadataUpdater(Protocol):
    def __call__(
        self,
        result: object,
        logging_obj: LiteLLMLoggingObject,
        model: str | None,
        kwargs: dict[str, object],
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        include_overhead: bool = True,
    ) -> None: ...


class _SupportedOpenAIParamsGetter(Protocol):
    def __call__(
        self,
        model: str,
        custom_llm_provider: str | None = None,
        request_type: Literal["chat_completion", "embeddings", "transcription"] = "chat_completion",
        base_model: str | None = None,
    ) -> list[str] | None: ...


class _NestedPathChecker(Protocol):
    def __call__(self, path: str) -> bool: ...


class _NestedValueDeleter(Protocol):
    def __call__(self, data: dict[str, object], path: str) -> dict[str, object]: ...


class _BaseModelFromMetadataGetter(Protocol):
    def __call__(self, metadata: Mapping[str, object] | None) -> str | None: ...


def _ocr_document_summary(document: object) -> str:
    if not isinstance(document, Mapping):
        return "default-message-value"
    doc: Final = cast(Mapping[str, object], document)  # cast-ok: ocr()/aocr() type the document as Mapping[str, object]
    location: Final = doc.get("document_url", doc.get("image_url"))
    if isinstance(location, str):
        header, separator, payload = location.partition(",")
        return f"{header} ({len(payload)} chars)" if separator and header.startswith("data:") else location
    file_input: Final = doc.get("file")
    mime_type: Final = doc.get("mime_type")
    kind: Final = f"file ({mime_type})" if isinstance(mime_type, str) else "file"
    if isinstance(file_input, PurePath):
        return f"{kind} {file_input.name}"
    if isinstance(file_input, bytes):
        return f"{kind} {len(file_input)} bytes"
    if isinstance(file_input, _NamedFile) and isinstance(file_input.name, str):
        return f"{kind} {PurePath(file_input.name).name}"
    return kind


# Runs once per call to check if the user wants to send their data anywhere - PostHog/Sentry/Slack/etc.


def function_setup(
    original_function: str,
    rules_obj: Rules,
    start_time: datetime.datetime,
    *args: Any,  # positional passthrough to the wrapped LLM call (ANN401 ignored, see .github/linters/ruff-strict.toml)
    is_async_call: bool = True,
    **kwargs: Any,  # kwargs-ok: forwarded to Logging()/callbacks, varies per call_type
) -> tuple[LiteLLMLoggingObject, dict[str, Any]]:
    ### NOTICES ###
    if litellm.set_verbose is True:
        verbose_logger.warning(
            "`litellm.set_verbose` is deprecated. Please set `os.environ['LITELLM_LOG'] = 'DEBUG'` for debug logs."
        )
    logging_obj: LiteLLMLoggingObject | None = None  # rebind-ok: set to the real object further down on success
    try:
        global callback_list, add_breadcrumb, user_logger_fn, Logging

        ## CUSTOM LLM SETUP ##
        custom_llm_setup()

        ## GET APPLIED GUARDRAILS
        applied_guardrails: Final = get_applied_guardrails(kwargs)

        ## LOGGING SETUP
        function_id: Final[str | None] = kwargs["id"] if "id" in kwargs else None

        ## LAZY LOAD COROUTINE CHECKER ##
        get_coroutine_checker_fn: Final = litellm_utils.get_coroutine_checker
        coroutine_checker: Final = get_coroutine_checker_fn()

        ## DYNAMIC CALLBACKS ##
        dynamic_callbacks: Final[list[str | Callable | CustomLogger] | None] = kwargs.pop("callbacks", None)
        with litellm.logging_callback_manager.callback_lists_lock:
            all_callbacks: Final = get_dynamic_callbacks(dynamic_callbacks=dynamic_callbacks)
            if len(all_callbacks) > 0:
                for callback in all_callbacks:
                    # check if callback is a string - e.g. "lago", "openmeter"
                    if isinstance(callback, str):
                        from litellm.litellm_core_utils.litellm_logging import init_custom_logger_compatible_class

                        callback = init_custom_logger_compatible_class(
                            callback,
                            internal_usage_cache=None,
                            llm_router=None,
                        )
                        if callback is None or any(
                            type(cb) is type(callback) or _same_v2_callback(cb, callback)
                            for cb in litellm._async_success_callback
                        ):  # don't double add a callback
                            continue
                    if callback not in litellm.input_callback:
                        litellm.input_callback.append(callback)
                    if callback not in litellm.success_callback:
                        litellm.logging_callback_manager.add_litellm_success_callback(callback)
                    if callback not in litellm.failure_callback:
                        litellm.logging_callback_manager.add_litellm_failure_callback(callback)
                    if callback not in litellm._async_success_callback:
                        litellm.logging_callback_manager.add_litellm_async_success_callback(callback)
                    if callback not in litellm._async_failure_callback:
                        litellm.logging_callback_manager.add_litellm_async_failure_callback(callback)
                print_verbose(
                    f"Initialized litellm callbacks, Async Success Callbacks: {litellm._async_success_callback}"
                )

            callbacks_to_set_up: Final = (
                list(set(litellm.input_callback + litellm.success_callback + litellm.failure_callback))
                if len(callback_list) == 0
                else []
            )
            if callbacks_to_set_up:
                callback_list = callbacks_to_set_up
            ## ASYNC CALLBACKS - safety net for callbacks added via direct append
            if len(litellm.input_callback) > 0:
                removed_async_items: list[int] = []
                for index, callback in enumerate(litellm.input_callback):
                    if coroutine_checker.is_async_callable(callback):
                        litellm.logging_callback_manager.add_litellm_input_callback(callback)
                        removed_async_items.append(index)

                # Pop the async items from input_callback in reverse order to avoid index issues
                for index in reversed(removed_async_items):
                    litellm.input_callback.pop(index)
            if len(litellm.success_callback) > 0:
                removed_async_items = []
                for index, callback in enumerate(litellm.success_callback):
                    if coroutine_checker.is_async_callable(callback):
                        litellm.logging_callback_manager.add_litellm_async_success_callback(callback)
                        removed_async_items.append(index)
                    elif callback == "dynamodb" or callback == "openmeter":
                        # dynamo is an async callback, it's used for the proxy and needs to be async
                        # we only support async dynamo db logging for acompletion/aembedding since that's used on proxy
                        litellm.logging_callback_manager.add_litellm_async_success_callback(callback)
                        removed_async_items.append(index)
                    elif callback in litellm._known_custom_logger_compatible_callbacks and isinstance(callback, str):
                        add_custom_logger_callback_to_specific_event(callback, "success")

                # Pop the async items from success_callback in reverse order to avoid index issues
                for index in reversed(removed_async_items):
                    litellm.success_callback.pop(index)

            if len(litellm.failure_callback) > 0:
                removed_async_items = []
                for index, callback in enumerate(litellm.failure_callback):
                    if coroutine_checker.is_async_callable(callback):
                        litellm.logging_callback_manager.add_litellm_async_failure_callback(callback)
                        removed_async_items.append(index)
                    elif callback in litellm._known_custom_logger_compatible_callbacks and isinstance(callback, str):
                        add_custom_logger_callback_to_specific_event(callback, "failure")

                # Pop the async items from failure_callback in reverse order to avoid index issues
                for index in reversed(removed_async_items):
                    litellm.failure_callback.pop(index)
        if callbacks_to_set_up:
            get_set_callbacks: Final[Callable[[], Callable[..., None]]] = litellm_utils.get_set_callbacks
            get_set_callbacks()(callback_list=callbacks_to_set_up, function_id=function_id)
        ### DYNAMIC CALLBACKS ###
        dynamic_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None
        dynamic_async_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None
        dynamic_failure_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None
        dynamic_async_failure_callbacks: Final[list[str | Callable[..., object] | CustomLogger] | None] = None
        if kwargs.get("success_callback", None) is not None and isinstance(kwargs["success_callback"], list):
            removed_async_items = []
            for index, callback in enumerate(kwargs["success_callback"]):
                if (
                    coroutine_checker.is_async_callable(_OPAQUE_VALUE.validate_python(callback))
                    or callback == "dynamodb"
                    or callback == "s3"
                ):
                    if dynamic_async_success_callbacks is not None and isinstance(
                        dynamic_async_success_callbacks, list
                    ):
                        dynamic_async_success_callbacks.append(callback)
                    else:
                        dynamic_async_success_callbacks = [callback]
                    removed_async_items.append(index)
            # Pop the async items from success_callback in reverse order to avoid index issues
            for index in reversed(removed_async_items):
                kwargs["success_callback"].pop(index)
            dynamic_success_callbacks = kwargs.pop("success_callback")
        if kwargs.get("failure_callback", None) is not None and isinstance(kwargs["failure_callback"], list):
            dynamic_failure_callbacks = kwargs.pop("failure_callback")

        if add_breadcrumb:
            try:
                from litellm.litellm_core_utils.core_helpers import safe_deep_copy, with_parent_otel_span_hidden

                details_to_log = safe_deep_copy(with_parent_otel_span_hidden(kwargs))
            except Exception:
                details_to_log = kwargs

            if litellm.turn_off_message_logging:
                # make a copy of the _model_Call_details and log it
                details_to_log.pop("messages", None)
                details_to_log.pop("input", None)
                details_to_log.pop("prompt", None)
            add_breadcrumb(
                category="litellm.llm_call",
                message=f"Keyword Args: {details_to_log}",
                level="info",
            )
        if "logger_fn" in kwargs:
            user_logger_fn = _OPAQUE_VALUE.validate_python(kwargs["logger_fn"])
        # INIT LOGGER - for user-specified integrations
        model: Final = args[0] if len(args) > 0 else kwargs.get("model", None)
        call_type: Final = original_function
        if (
            call_type == CallTypes.completion.value
            or call_type == CallTypes.acompletion.value
            or call_type == CallTypes.anthropic_messages.value
        ):
            messages = None
            if len(args) > 1:
                messages = _OPAQUE_VALUE.validate_python(args[1])
            elif kwargs.get("messages", None):
                messages = _OPAQUE_VALUE.validate_python(kwargs["messages"])
            ### PRE-CALL RULES ###
            Rules: Final = litellm_utils.Rules
            if (
                Rules.has_pre_call_rules()
                and isinstance(messages, list)
                and len(messages) > 0
                and isinstance(messages[0], dict)
                and "content" in messages[0]
            ):
                buffer: Final = StringIO()
                for m in messages:
                    content = m.get("content", "")
                    if content is not None and isinstance(content, str):
                        buffer.write(content)

                rules_obj.pre_call_rules(
                    input=buffer.getvalue(),
                    model=model,
                )
        elif call_type == CallTypes.embedding.value or call_type == CallTypes.aembedding.value:
            messages = args[1] if len(args) > 1 else kwargs.get("input", None)
        elif call_type == CallTypes.image_generation.value or call_type == CallTypes.aimage_generation.value:
            messages = _OPAQUE_VALUE.validate_python(args[0] if len(args) > 0 else kwargs["prompt"])
        elif call_type == CallTypes.moderation.value or call_type == CallTypes.amoderation.value:
            messages = _OPAQUE_VALUE.validate_python(args[1] if len(args) > 1 else kwargs["input"])
        elif call_type == CallTypes.atext_completion.value or call_type == CallTypes.text_completion.value:
            messages = args[0] if len(args) > 0 else kwargs.get("prompt")
        elif call_type == CallTypes.rerank.value or call_type == CallTypes.arerank.value:
            messages = kwargs.get("query")
        elif call_type in (CallTypes.search.value, CallTypes.asearch.value):
            search_query: Final = args[0] if len(args) > 0 else kwargs.get("query")
            messages = (
                "\n".join(part for part in search_query if isinstance(part, str))
                if isinstance(search_query, list)
                else search_query
            )
        elif call_type in (CallTypes.image_edit.value, CallTypes.aimage_edit.value):
            messages = args[1] if len(args) > 1 else kwargs.get("prompt")
        elif call_type in (CallTypes.ocr.value, CallTypes.aocr.value):
            messages = _ocr_document_summary(args[1] if len(args) > 1 else kwargs.get("document"))
        elif call_type == CallTypes.atranscription.value or call_type == CallTypes.transcription.value:
            _file_obj: Final = _OPAQUE_VALUE.validate_python(args[1] if len(args) > 1 else kwargs["file"])
            # Lazy import audio_utils.utils only when needed for transcription calls
            audio_utils: Final = _get_cached_audio_utils()
            file_checksum: Final = audio_utils.get_audio_file_content_hash(file_obj=_file_obj)
            if "metadata" in kwargs:
                kwargs["metadata"]["file_checksum"] = file_checksum
            else:
                kwargs["metadata"] = {"file_checksum": file_checksum}
            messages = file_checksum
        elif call_type == CallTypes.aspeech.value or call_type == CallTypes.speech.value:
            messages = _OPAQUE_VALUE.validate_python(kwargs.get("input", "speech"))
        elif call_type == CallTypes.aresponses.value or call_type == CallTypes.responses.value:
            # Handle both 'input' (standard Responses API) and 'messages' (Cursor chat format)
            messages = _OPAQUE_VALUE.validate_python(
                args[0] if len(args) > 0 else kwargs.get("input") or kwargs.get("messages", "default-message-value")
            )
        elif (
            call_type == CallTypes.generate_content.value
            or call_type == CallTypes.agenerate_content.value
            or call_type == CallTypes.generate_content_stream.value
            or call_type == CallTypes.agenerate_content_stream.value
        ):
            try:
                from litellm.google_genai.adapters.transformation import (
                    GoogleGenAIAdapter,
                )
                from litellm.litellm_core_utils.prompt_templates.common_utils import (
                    get_last_user_message,
                )

                contents_param: Final = _OPAQUE_VALUE.validate_python(
                    args[1] if len(args) > 1 else kwargs.get("contents")
                )
                model_param: Final[str] = args[0] if len(args) > 0 else kwargs.get("model", "")

                if contents_param:
                    adapter: Final = GoogleGenAIAdapter()
                    transformed: Final = adapter.translate_generate_content_to_completion(
                        model=model_param,
                        contents=contents_param,
                        config=kwargs.get("config"),
                    )
                    transformed_messages: Final = transformed.get("messages", [])
                    messages = get_last_user_message(transformed_messages) or "default-message-value"
                else:
                    messages = "default-message-value"
            except Exception as e:
                verbose_logger.debug("Error extracting messages from Google contents: %s", e)
                messages = "default-message-value"
        elif call_type in NON_INFERENCE_CALL_TYPES:
            messages = []
        else:
            messages = "default-message-value"
        stream = False
        if _is_streaming_request(
            kwargs=kwargs,
            call_type=call_type,
        ):
            stream = True
        get_litellm_logging_class: Final[_LoggingClassGetter] = litellm_utils.get_litellm_logging_class
        # Victim for object pool
        logging_obj = get_litellm_logging_class()(  # rebind-ok: 2nd assignment to logging_obj (see initial None above)
            model=model,
            messages=messages,
            stream=stream,
            litellm_call_id=kwargs["litellm_call_id"],
            litellm_trace_id=kwargs.get("litellm_trace_id"),
            function_id=function_id or "",
            call_type=call_type,
            start_time=start_time,
            dynamic_success_callbacks=dynamic_success_callbacks,
            dynamic_failure_callbacks=dynamic_failure_callbacks,
            dynamic_async_success_callbacks=dynamic_async_success_callbacks,
            dynamic_async_failure_callbacks=dynamic_async_failure_callbacks,
            kwargs=kwargs,
            applied_guardrails=applied_guardrails,
            supports_correlation_logging=is_async_call,
        )
        ## check if metadata is passed in
        litellm_params: Final[dict[str, object]] = {"api_base": ""}
        if "metadata" in kwargs:
            litellm_params["metadata"] = kwargs["metadata"]
        if "litellm_metadata" in kwargs and isinstance(kwargs["litellm_metadata"], dict):
            litellm_params["litellm_metadata"] = kwargs["litellm_metadata"]
            # For endpoints like /v1/messages that use "litellm_metadata" instead
            # of "metadata" (to avoid conflicting with provider API metadata fields),
            # populate litellm_params["metadata"] so callbacks (e.g. Langfuse) that
            # read API key info from litellm_params["metadata"] see the fields.
            if not litellm_params.get("metadata"):
                litellm_params["metadata"] = kwargs["litellm_metadata"].copy()

        logging_obj.update_environment_variables(
            model=model,
            user="",
            optional_params={},
            litellm_params=litellm_params,
            stream_options=kwargs.get("stream_options", None),
        )
        return logging_obj, kwargs
    except Exception as e:
        # If Logging() was constructed above before this failed, its __init__ already
        # mutated trace_id_var/session_id_var - restore them *before* logging the
        # exception below, since we're about to raise without ever returning
        # logging_obj to the caller's wrapper()/wrapper_async() (which would
        # otherwise be the one doing this restore). Restoring first means this
        # diagnostic log line itself doesn't get stamped with a call's ids when
        # that call never actually produced a usable logging object.
        if logging_obj is not None:
            _restore_correlation_context_if_supported(logging_obj)
        verbose_logger.exception("litellm.utils.py::function_setup() - [Non-Blocking] Error in function_setup")
        raise e


def dispatch_success_logging(
    logging_obj: LiteLLMLoggingObject,
    result: object,
    start_time: datetime.datetime,
    end_time: datetime.datetime,
    is_completion_with_fallbacks: bool,
    is_litellm_internal_call: bool,
) -> None:
    if is_litellm_internal_call:
        return

    _schedule_async_success_logging(
        logging_obj=logging_obj,
        result=result,
        start_time=start_time,
        end_time=end_time,
        is_completion_with_fallbacks=is_completion_with_fallbacks,
    )
    if not logging_obj.defer_async_logging:
        logging_obj.handle_sync_success_callbacks_for_async_calls(
            result=result,
            start_time=start_time,
            end_time=end_time,
        )


def _unread_speech_upstream(result: object, call_type: str, stream_requested: bool) -> httpx.Response | None:
    if (
        not stream_requested
        or call_type not in _SPEECH_CALL_TYPES
        or not isinstance(result, HttpxBinaryResponseContent)
    ):
        return None
    return result.unread_response()


async def _close_unread_speech(result: object, call_type: str, stream_requested: bool) -> None:
    unread_speech: Final = _unread_speech_upstream(result, call_type, stream_requested)
    if unread_speech is not None:
        with contextlib.suppress(Exception):
            await unread_speech.aclose()


def _close_unread_speech_sync(result: object, call_type: str, stream_requested: bool) -> None:
    unread_speech: Final = _unread_speech_upstream(result, call_type, stream_requested)
    if unread_speech is not None:
        with contextlib.suppress(Exception):
            unread_speech.close()


def _bill_failed_speech_stream(logging_obj: LiteLLMLoggingObject, result: object) -> None:
    logging_obj.record_partial_usage_for_failure(Usage(), logging_obj.response_cost_calculator(result=result) or 0.0)


def _speech_stream_error_mapper(
    model: str | None, logging_obj: LiteLLMLoggingObject
) -> Callable[[httpx.TransportError], Exception]:
    llm_provider: Final = str(logging_obj.model_call_details.get("custom_llm_provider") or "")

    def map_error(error: httpx.TransportError) -> Exception:
        if isinstance(error, httpx.TimeoutException):
            return litellm.Timeout(message=str(error), model=model or "", llm_provider=llm_provider)
        return litellm.APIConnectionError(message=str(error), llm_provider=llm_provider, model=model or "")

    return map_error


def _async_speech_end_logger(
    logging_obj: LiteLLMLoggingObject,
    result: object,
    start_time: datetime.datetime,
    is_completion_with_fallbacks: bool,
    is_litellm_internal_call: bool,
) -> Callable[[StreamEnd], Awaitable[None]]:
    async def log_speech_end(end: StreamEnd) -> None:
        end_time: Final = datetime.datetime.now()  # noqa: DTZ005  # matches the naive start_time the wrapper took
        match end:
            case StreamFailed(error=error):
                if is_litellm_internal_call:
                    return
                traceback_exception: Final = "".join(traceback.format_exception(error))
                _bill_failed_speech_stream(logging_obj, result)
                unbind_budget_reservation_from_callbacks(logging_obj.litellm_params)
                logging_obj.failure_handler(error, traceback_exception, start_time, end_time, for_async_request=True)
                await logging_obj.async_failure_handler(error, traceback_exception, start_time, end_time)
                return
            case StreamClosedEarly():
                logging_obj.record_client_disconnect()
            case StreamCompleted():
                pass
        dispatch_success_logging(
            logging_obj=logging_obj,
            result=result,
            start_time=start_time,
            end_time=end_time,
            is_completion_with_fallbacks=is_completion_with_fallbacks,
            is_litellm_internal_call=is_litellm_internal_call,
        )

    return log_speech_end


def _sync_speech_end_logger(
    logging_obj: LiteLLMLoggingObject,
    result: object,
    start_time: datetime.datetime,
    is_litellm_internal_call: bool,
    executor: BoundedLoggingThreadPoolExecutor,
) -> Callable[[StreamEnd], None]:
    ctx: Final = contextvars.copy_context()

    def log_speech_end(end: StreamEnd) -> None:
        end_time: Final = datetime.datetime.now()  # noqa: DTZ005  # matches the naive start_time the wrapper took
        match end:
            case StreamFailed(error=error):
                _bill_failed_speech_stream(logging_obj, result)
                logging_obj.failure_handler(error, "".join(traceback.format_exception(error)), start_time, end_time)
                return
            case StreamClosedEarly():
                logging_obj.record_client_disconnect()
            case StreamCompleted():
                pass
        if is_litellm_internal_call:
            return
        executor.submit(ctx.run, logging_obj.success_handler, result, start_time, end_time)

    return log_speech_end


def _schedule_sync_success_logging(
    logging_obj: LiteLLMLoggingObject,
    result: object,
    start_time: datetime.datetime,
    end_time: datetime.datetime,
    executor: BoundedLoggingThreadPoolExecutor,
) -> None:
    if not logging_obj.claim_sync_success_log():
        return
    executor.submit(contextvars.copy_context().run, logging_obj.success_handler, result, start_time, end_time)


def _schedule_async_success_logging(
    logging_obj: LiteLLMLoggingObject,
    result: object,
    start_time: datetime.datetime,
    end_time: datetime.datetime,
    is_completion_with_fallbacks: bool,
) -> None:
    """Fire the async success log for ``result`` now, or park it on the logging object while
    the proxy defers logging past its post-call guardrails.

    Nested @client wrappers (Anthropic Messages over the chat adapter, chat over the Responses
    bridge) each exit through here with the same logging object and their own shape of the same
    response. The innermost wrapper always exits first, since the outer one is awaiting it, so it
    claims the async success log here, synchronously, and the outer wrapper returns without
    enqueuing: one request queues one handler, whatever the handler tasks do later. The deferred
    slot keeps the same innermost-wins rule: the provider-shaped result is the one the spend log
    reads usage from, and the outer wrapper never swaps in its client-shaped translation.
    """
    if not logging_obj.claim_async_success_log():
        return

    def _enqueue_async_logging() -> None:
        from litellm.responses.streaming_iterator import spawn_logging_task

        if logging_obj.defer_async_logging:
            logging_obj.handle_sync_success_callbacks_for_async_calls(
                result=result, start_time=start_time, end_time=end_time
            )
        logging_obj.mark_async_success_log_enqueued()
        spawn_logging_task(
            asyncio.get_running_loop(),
            _client_async_logging_helper(
                logging_obj=logging_obj,
                result=result,
                start_time=start_time,
                end_time=end_time,
                is_completion_with_fallbacks=is_completion_with_fallbacks,
            ),
            task_name="success callback enqueue",
        )

    if not logging_obj.defer_async_logging:
        _enqueue_async_logging()
        return
    if logging_obj.enqueue_deferred_logging is not None:
        return
    logging_obj.deferred_success_result = (  # rebind-ok: capture the innermost wrapper before dispatch
        result,
        start_time,
        end_time,
    )
    logging_obj.enqueue_deferred_logging = _enqueue_async_logging


async def _client_async_logging_helper(
    logging_obj: LiteLLMLoggingObject,
    result: object,
    start_time: datetime.datetime,
    end_time: datetime.datetime,
    is_completion_with_fallbacks: bool,
):
    if (
        is_completion_with_fallbacks is False
    ):  # don't log the parent event litellm.completion_with_fallbacks as a 'log_success_event', this will lead to double logging the same call - https://github.com/BerriAI/litellm/issues/7477
        print_verbose(
            f"Async Wrapper: Completed Call, calling async_success_handler: {logging_obj.async_success_handler}"
        )
        ################################################
        # Async Logging Worker
        ################################################
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
            async_coroutine=logging_obj.async_success_handler(result=result, start_time=start_time, end_time=end_time),
            on_discard=logging_obj.release_held_sync_success,
        )


_CALL_TYPES_THE_WRAPPER_RETRIES: Final = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
        CallTypes.responses.value,
        CallTypes.aresponses.value,
    }
)
_CALL_TYPES_WITH_FALLBACK_ATTEMPTS: Final = frozenset({CallTypes.completion.value, CallTypes.acompletion.value})


class _RetryOwnership(NamedTuple):
    reads_global: bool
    retries_itself: bool


def _retry_ownership(call_type: str, kwargs: Mapping[str, object]) -> _RetryOwnership:
    leaves_retries_to_fallback_attempts: Final = call_type in _CALL_TYPES_WITH_FALLBACK_ATTEMPTS and uses_fallbacks(
        kwargs
    )
    return _RetryOwnership(
        reads_global=not inside_retrying_call.get() and not leaves_retries_to_fallback_attempts,
        retries_itself=call_type in _CALL_TYPES_THE_WRAPPER_RETRIES and not leaves_retries_to_fallback_attempts,
    )


def _get_wrapper_num_retries(
    kwargs: dict[str, object], exception: Exception, *, reads_global: bool
) -> tuple[object, dict[str, object]]:
    """
    Get the number of retries from the kwargs and the retry policy.
    Used for the wrapper functions.
    """

    num_retries = kwargs.get("num_retries", None)
    if num_retries is None and reads_global:
        num_retries = litellm.num_retries
    if kwargs.get("retry_policy", None):
        get_num_retries_from_retry_policy: Final[Callable[..., int | None]] = (
            litellm_utils.get_num_retries_from_retry_policy
        )
        reset_retry_policy: Final = litellm_utils.reset_retry_policy
        retry_policy_num_retries: Final[int | None] = get_num_retries_from_retry_policy(
            exception=exception,
            retry_policy=kwargs.get("retry_policy"),
        )
        kwargs["retry_policy"] = reset_retry_policy()
        if retry_policy_num_retries is not None:
            num_retries = retry_policy_num_retries

    return num_retries, kwargs


def _get_wrapper_timeout(kwargs: dict[str, object]) -> object:
    from litellm.litellm_core_utils.litellm_logging import Logging

    if kwargs.get("stream") is not True:
        return kwargs.get("timeout")
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, Logging) and logging_obj.applied_timeout is not None:
        return logging_obj.applied_timeout
    stream_timeout: Final = kwargs.get("stream_timeout")
    return kwargs.get("timeout") if stream_timeout is None else stream_timeout


def _runs_as_async_success_callback(callback: str | Callable[..., object] | CustomLogger) -> bool:
    get_coroutine_checker: Final = litellm_utils.get_coroutine_checker
    return get_coroutine_checker().is_async_callable(callback) or callback in ("dynamodb", "s3")


def split_dynamic_success_callbacks(
    callbacks: Sequence[str | Callable[..., object] | CustomLogger],
) -> tuple[
    tuple[str | Callable[..., object] | CustomLogger, ...], tuple[str | Callable[..., object] | CustomLogger, ...]
]:
    return (
        tuple(callback for callback in callbacks if not _runs_as_async_success_callback(callback)),
        tuple(callback for callback in callbacks if _runs_as_async_success_callback(callback)),
    )


def check_coroutine(value: object) -> bool:
    get_coroutine_checker: Final = litellm_utils.get_coroutine_checker
    return get_coroutine_checker().is_async_callable(value)


def _deployment_provider(kwargs: Mapping[str, object]) -> str:
    model: Final = kwargs.get("model")
    custom_llm_provider: Final = kwargs.get("custom_llm_provider")
    api_base: Final = kwargs.get("api_base")
    if not isinstance(model, str):
        return ""
    try:
        return litellm.get_llm_provider(
            model=model,
            custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
            api_base=api_base if isinstance(api_base, str) else None,
        )[1]
    except BadRequestError:
        return ""


async def async_pre_call_deployment_hook(
    kwargs: Mapping[str, object], call_type: str, *, include_v2: bool = False
) -> dict[str, Any]:  # mutable-ok: callers merge the returned kwargs
    """
    Allow modifying the request just before it's sent to the deployment.

    Use this instead of 'async_pre_call_hook' when you need to modify the request AFTER a deployment is selected, but BEFORE the request is sent.
    """
    typed_call_type: Final = _DEPLOYMENT_HOOK_CALL_TYPES.get(call_type)

    route: Final[object] = getattr(kwargs.get("litellm_logging_obj"), "call_type", None)
    resolved: Final = resolve_deployment_request_fields(kwargs, route)
    if isinstance(resolved, MalformedField):
        model: Final = kwargs.get("model")
        raise MalformedRequestFieldError(
            message=resolved.message,
            model=model if isinstance(model, str) else None,
            llm_provider=_deployment_provider(kwargs),
            body={"type": "invalid_request_error", "param": resolved.field},
        )
    modified_kwargs = dict(resolved)
    callbacks: Final = litellm.callbacks
    if (
        include_v2
        and Hook.pre_deployment_call in CustomLoggerV2.declared_hooks
        and (subscribers := hook_subscribers(Hook.pre_deployment_call, callbacks, admit=Admit.every_logger)).has_v2
    ):
        modified_kwargs = kwargs_after(  # rebind-ok: whatever the last hook returned
            await run_subscribers(
                subscribers,
                KwargsFields(modified_kwargs, PROXY_REQUEST_KEYS),
                partial(_start_pre_deployment, typed_call_type),
            )
        )
    else:
        for callback in callbacks:
            if isinstance(callback, CustomLogger):
                result = await callback.async_pre_call_deployment_hook(modified_kwargs, typed_call_type)
                if result is not None:
                    modified_kwargs = result

    return _unstreamed_when_post_call_guardrails_apply(modified_kwargs, typed_call_type)  # pyright: ignore[reportArgumentType]  # whatever the last hook returned, as before


def _start_pre_deployment(
    call_type: CallTypes | None, callback: object, kwargs: object
) -> Awaitable[Patch | None] | None:
    if not isinstance(callback, CustomLogger):
        return None
    return _pre_deployment(callback, kwargs, call_type)


async def _pre_deployment(callback: CustomLogger, kwargs: object, call_type: CallTypes | None) -> Patch | None:
    result: Final = await callback.async_pre_call_deployment_hook(kwargs, call_type)  # pyright: ignore[reportArgumentType, reportUnknownMemberType, reportUnknownVariableType]  # the request dict as the previous hook left it
    return None if result is None else kwargs_patch(kwargs, result)  # pyright: ignore[reportUnknownArgumentType]  # see above


def _unstreamed_when_post_call_guardrails_apply(
    kwargs: dict[str, object], call_type: CallTypes | None
) -> dict[str, object]:
    from litellm.litellm_core_utils.audio_utils.transcription_streaming import transcription_stream_requested

    if (
        call_type is not CallTypes.atranscription
        or not transcription_stream_requested(kwargs.get("stream"))
        or _deployment_provider(kwargs) not in (LlmProviders.OPENAI.value, LlmProviders.AZURE.value)
    ):
        return kwargs
    streamed_request: Final = _guardrail_view_of_requested_stream(kwargs)
    custom_guardrail_class: Final = _get_cached_custom_guardrail()
    if not any(
        isinstance(callback, custom_guardrail_class) and callback.runs_post_call_deployment_hook(streamed_request)
        for callback in litellm.callbacks
    ):
        return kwargs
    return {**kwargs, "stream": False}


async def async_post_call_success_deployment_hook(
    request_data: dict,  # mutable-ok: the attempt's request dict the hooks receive
    response: object,
    call_type: CallTypes | None,
    *,
    include_v2: bool = False,
) -> object:
    """
    Allow modifying / reviewing the response just after it's received from the deployment.
    """
    from litellm.litellm_core_utils.redact_messages import without_hidden_token_data

    return await without_hidden_token_data(
        response, _post_call_success_deployment_response(request_data, response, call_type, include_v2=include_v2)
    )


async def _post_call_success_deployment_response(
    request_data: dict[str, object],  # mutable-ok: the attempt's request dict the hooks receive
    response: object,
    call_type: CallTypes | None,
    *,
    include_v2: bool,
) -> object:
    try:
        typed_call_type = CallTypes(call_type)
    except ValueError:
        typed_call_type = None  # unknown call type

    callbacks: Final = litellm.callbacks
    if (
        include_v2
        and Hook.post_deployment_success in CustomLoggerV2.declared_hooks
        and (subscribers := hook_subscribers(Hook.post_deployment_success, callbacks, admit=Admit.every_logger)).has_v2
    ):
        from litellm.litellm_core_utils.redact_messages import TokenDataCheckedFields

        fields: Final = ResultFields(request_data, PROXY_REQUEST_KEYS, Field.response, response)  # pyright: ignore[reportUnknownArgumentType]  # the attempt's request dict
        _ = kwargs_after(
            await run_subscribers(
                subscribers,
                TokenDataCheckedFields(fields),
                partial(_start_post_deployment_success, fields, typed_call_type),
            )
        )
        return fields.value

    modified_response = response  # rebind-ok: each hook may replace it
    for callback in callbacks:
        if isinstance(callback, CustomLogger):
            result = await _post_deployment_success(callback, request_data, modified_response, typed_call_type)
            if result is not None:
                modified_response = result

    return modified_response


def _start_post_deployment_success(
    fields: ResultFields, call_type: CallTypes | None, callback: object, request_data: object
) -> Awaitable[Patch | None] | None:
    if not isinstance(callback, CustomLogger):
        return None
    return _post_deployment_success_patch(callback, request_data, fields.value, call_type)


async def _post_deployment_success_patch(
    callback: CustomLogger, request_data: object, response: object, call_type: CallTypes | None
) -> Patch | None:
    result: Final = await _post_deployment_success(callback, request_data, response, call_type)
    return None if result is None else Patch().set(Field.deprecated_response_obj, result)


async def _post_deployment_success(
    callback: CustomLogger, request_data: object, response: object, call_type: CallTypes | None
) -> object:
    from litellm.litellm_core_utils.redact_messages import without_hidden_token_data

    try:
        return await without_hidden_token_data(
            response,
            callback.async_post_call_success_deployment_hook(
                request_data,  # pyright: ignore[reportArgumentType]  # the attempt's request dict
                cast(LLMResponseTypes, response),
                call_type,
            ),
        )
    except Exception:  # noqa: BLE001  # a broken callback must not fail a completed request
        if isinstance(callback, CustomGuardrail):
            raise
        verbose_logger.exception(
            "async_post_call_success_deployment_hook error in %s for call_type=%s",
            type(callback).__name__,
            call_type,
        )
        return None


async def async_post_call_failure_deployment_hook(
    request_data: Mapping[str, object], exception: Exception, call_type: str, *, include_v2: bool = False
) -> None:
    """
    Notify CustomLogger callbacks that a deployment attempt failed.

    Unlike its pre-call/post-success siblings, this wraps each callback call
    in its own try/except: it runs on the wrapper's exception path, so a
    broken callback must never replace the real exception that's about to be
    re-raised to the caller.

    Reads ``fallback_depth`` off ``request_data`` (set by ``Router`` on each
    fallback hop) and passes it through to the callback; ``None`` when
    missing or not an int, since a bare SDK call has no fallback chain.

    Callbacks receive a same-class snapshot of ``exception``, not the live
    object that's about to be re-raised, so a callback setting an attribute
    on it (e.g. ``status_code``) cannot change what the real caller sees.
    ``request_data`` omits ``attempted_targets``: unlike the rest of this
    attempt's own kwargs, it's the *same* object shared by reference across
    every hop of the live fallback walk, so a callback calling ``.record()``
    on it would make the router skip a deployment it hasn't actually tried.
    """
    typed_call_type: Final = _DEPLOYMENT_HOOK_CALL_TYPES.get(call_type)

    _raw_fallback_depth: Final = request_data.get("fallback_depth")
    fallback_depth: Final = _raw_fallback_depth if isinstance(_raw_fallback_depth, int) else None
    safe_request_data: Final = MappingProxyType({k: v for k, v in request_data.items() if k != "attempted_targets"})
    safe_exception: Final = _snapshot_exception_for_hook(exception)

    callbacks: Final = litellm.callbacks
    if (
        include_v2
        and Hook.post_deployment_failure in CustomLoggerV2.declared_hooks
        and (subscribers := hook_subscribers(Hook.post_deployment_failure, callbacks, admit=Admit.every_logger)).has_v2
    ):
        fields: Final = ResultFields(safe_request_data, PROXY_REQUEST_KEYS, Field.error, safe_exception)
        result: Final = await run_subscribers(
            subscribers, fields, partial(_start_post_deployment_failure, fields, typed_call_type, fallback_depth)
        )
        if isinstance(result.outcome, Abort):
            verbose_logger.debug(
                "async_post_call_failure_deployment_hook: a v2 abort keeps the original failure: %s",
                result.outcome.message,
            )
            return
        _ = kwargs_after(result)
        return
    for callback in callbacks:
        if isinstance(callback, CustomLogger):
            await _post_deployment_failure(callback, safe_request_data, safe_exception, typed_call_type, fallback_depth)


def _start_post_deployment_failure(
    fields: ResultFields,
    call_type: CallTypes | None,
    fallback_depth: int | None,
    callback: object,
    request_data: object,
) -> Awaitable[None] | None:
    if not isinstance(callback, CustomLogger):
        return None
    return _post_deployment_failure(callback, request_data, fields.value, call_type, fallback_depth)


async def _post_deployment_failure(
    callback: CustomLogger,
    request_data: object,
    exception: object,
    call_type: CallTypes | None,
    fallback_depth: int | None,
) -> None:
    try:
        if _accepts_fallback_depth_kwarg_for_class(type(callback)):
            await callback.async_post_call_failure_deployment_hook(
                request_data,  # pyright: ignore[reportArgumentType]  # the attempt's read-only request view
                exception,  # pyright: ignore[reportArgumentType]  # the exception snapshot
                call_type,
                fallback_depth=fallback_depth,
            )
        else:
            await callback.async_post_call_failure_deployment_hook(
                request_data,  # pyright: ignore[reportArgumentType]  # see above
                exception,  # pyright: ignore[reportArgumentType]  # see above
                call_type,
            )
    except Exception as callback_error:  # noqa: BLE001  # a broken callback must not mask the real failure
        verbose_logger.debug(
            "async_post_call_failure_deployment_hook error in %s: %s",
            type(callback).__name__,
            callback_error,
        )


def post_call_processing(
    original_response: object,
    model,
    optional_params: dict | None,
    original_function: Callable[..., object],
    rules_obj: Rules,
):
    try:
        if original_response is None:
            pass
        else:
            call_type: Final = original_function.__name__
            if call_type == CallTypes.completion.value or call_type == CallTypes.acompletion.value:
                is_coroutine: Final = check_coroutine(original_response)
                if is_coroutine is True:
                    pass
                else:
                    if isinstance(original_response, ModelResponse) and len(original_response.choices) > 0:
                        model_response: Final[str | None] = original_response.choices[0].message.content
                        if model_response is not None:
                            ### POST-CALL RULES ###
                            rules_obj.post_call_rules(input=model_response, model=model)
                            ### JSON SCHEMA VALIDATION ###
                            # Per-request flag takes priority over global flag
                            _per_request_validation: Final = (
                                optional_params.get("enable_json_schema_validation")
                                if optional_params is not None
                                else None
                            )
                            _enable_json_schema_validation: Final = (
                                _per_request_validation
                                if _per_request_validation is not None
                                else litellm.enable_json_schema_validation
                            )
                            if _enable_json_schema_validation is True:
                                try:
                                    if (
                                        optional_params is not None
                                        and "response_format" in optional_params
                                        and optional_params["response_format"] is not None
                                    ):
                                        json_response_format: dict | None = None
                                        if (
                                            isinstance(
                                                optional_params["response_format"],
                                                dict,
                                            )
                                            and optional_params["response_format"].get("json_schema") is not None
                                        ):
                                            json_response_format = optional_params["response_format"]
                                        elif _parsing._completions.is_basemodel_type(  # pyright: ignore[reportPrivateUsage]  # OpenAI parser helper is private
                                            optional_params["response_format"]
                                        ):
                                            json_response_format = type_to_response_format_param(
                                                response_format=optional_params["response_format"]
                                            )
                                        if json_response_format is not None:
                                            litellm.litellm_core_utils.json_validation_rule.validate_schema(
                                                schema=json_response_format["json_schema"]["schema"],
                                                response=model_response,
                                            )
                                except TypeError:
                                    pass
                            if (
                                optional_params is not None
                                and "response_format" in optional_params
                                and isinstance(optional_params["response_format"], dict)
                                and "type" in optional_params["response_format"]
                                and optional_params["response_format"]["type"] == "json_object"
                                and "response_schema" in optional_params["response_format"]
                                and isinstance(
                                    optional_params["response_format"]["response_schema"],
                                    dict,
                                )
                                and "enforce_validation" in optional_params["response_format"]
                                and optional_params["response_format"]["enforce_validation"] is True
                            ):
                                # schema given, json response expected, and validation enforced
                                litellm.litellm_core_utils.json_validation_rule.validate_schema(
                                    schema=optional_params["response_format"]["response_schema"],
                                    response=model_response,
                                )

    except Exception as e:
        raise e


def _get_call_type_from_public_name(function_name: str) -> str:
    match function_name:
        case "arealtime":
            return CallTypes.arealtime.value
        case "aresponses_websocket":
            return CallTypes.aresponses_websocket.value
        case _:
            return function_name


def _is_litellm_router_call(kwargs: Mapping[str, object]) -> bool:
    """Router completion stamps the group on metadata, generic endpoints on litellm_metadata."""
    metadata_buckets: Final = (kwargs.get("metadata"), kwargs.get("litellm_metadata"))
    return any(isinstance(bucket, Mapping) and "model_group" in bucket for bucket in metadata_buckets)


def clamp_max_tokens(
    model: object,
    args: tuple[object, ...],
    kwargs: dict[str, object],  # mutable-ok: the @client wrapper rewrites the call's own kwargs
    call_type: str,
) -> None:
    if (
        kwargs.get("max_tokens", None) is not None
        and model is not None
        and litellm.modify_params is True
        and call_type in (CallTypes.acompletion.value, CallTypes.completion.value, CallTypes.anthropic_messages.value)
    ):
        try:
            base_model = model
            if kwargs.get("hf_model_name", None) is not None:
                base_model = f"huggingface/{kwargs.get('hf_model_name')}"
            messages = None
            if len(args) > 1:
                messages = args[1]
            elif kwargs.get("messages", None):
                messages = kwargs["messages"]
            api_base: Final = kwargs.get("api_base")
            provider: Final = kwargs.get("custom_llm_provider")
            kwargs["max_tokens"] = _get_modified_max_tokens()(
                model=model,
                base_model=base_model,
                messages=messages,
                user_max_tokens=kwargs.get("max_tokens"),
                buffer_num=None,
                buffer_perc=None,
                api_base=api_base if isinstance(api_base, str) and api_base else None,
                api_key=model_info_lookup_api_key(
                    str(model),
                    provider if isinstance(provider, str) else None,
                    sent_bearer_credential(call_headers(kwargs), kwargs.get("api_key")),
                ),
                deployment_model_info=deployment_model_info(kwargs),
                custom_llm_provider=provider if isinstance(provider, str) else None,
            )
        except Exception as e:
            print_verbose(f"Error while checking max token limit: {e}")


_SYNC_RETRIES_NEED_TENACITY: Final = (
    "tenacity is not installed, so LiteLLM skipped its own num_retries retries for this sync call. "
    "Run `pip install tenacity` to enable them."
)


_LoggedCall = TypeVar("_LoggedCall", bound=Callable[..., object])


# A Claude subscription only answers Messages, so files, batches and skills keep the deployment api key.
_SPENDS_CLAUDE_SUBSCRIPTION: Final = frozenset(
    {
        "completion",
        "acompletion",
        "text_completion",
        "atext_completion",
        "responses",
        "aresponses",
        "anthropic_messages",
    }
)


def _subscription_plan(
    operation: str, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> SubscriptionWithApiKey | None:
    if operation not in _SPENDS_CLAUDE_SUBSCRIPTION or not kwargs.get("litellm_credential_name"):
        return None
    from litellm.llms.claude_subscription_preference import subscription_with_api_key

    return subscription_with_api_key(kwargs, args[0] if args else kwargs.get("model"))


def _subscription_first(call: _LoggedCall) -> _LoggedCall:
    def spend(*args: object, **kwargs: object) -> object:  # kwargs-ok: forwards the public call shape
        # `client` copies the public entry point's name onto this wrapper
        plan: Final = _subscription_plan(spend.__name__, args, kwargs)
        return call(*args, **kwargs) if plan is None else plan.run(lambda request: call(*args, **request))

    return cast("_LoggedCall", spend)  # cast-ok: same signature as the wrapped call


def _async_subscription_first(call: _LoggedCall) -> _LoggedCall:
    run: Final = cast("Callable[..., Awaitable[object]]", call)  # cast-ok: only decorates coroutine functions

    async def spend(*args: object, **kwargs: object) -> object:  # kwargs-ok: forwards the public call shape
        # `client` copies the public entry point's name onto this wrapper
        plan: Final = _subscription_plan(spend.__name__, args, kwargs)
        return await (run(*args, **kwargs) if plan is None else plan.arun(lambda request: run(*args, **request)))

    return cast("_LoggedCall", spend)  # cast-ok: same signature as the wrapped call


def client(original_function):
    from litellm.litellm_core_utils.core_helpers import max_retries_per_request_hit

    Rules: Final = litellm_utils.Rules
    rules_obj: Final = Rules()

    @wraps(original_function)
    @_subscription_first
    def wrapper(*args, **kwargs):
        # DO NOT MOVE THIS. It always needs to run first
        # Check if this is an async function. If so only execute the async function
        apply_best_effort_alias(cast("dict[str, object]", kwargs))  # cast-ok: Python keyword names are strings
        call_type: Final = _get_call_type_from_public_name(original_function.__name__)
        reads_global, retries_itself = _retry_ownership(call_type, kwargs)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
        if _is_async_request(kwargs):
            # [OPTIONAL] CHECK MAX RETRIES / REQUEST
            if max_retries_per_request_hit(kwargs, litellm.num_retries_per_request):
                raise Exception("Max retries per request hit!")

            # MODEL CALL
            result = original_function(*args, **kwargs)
            if _is_streaming_request(
                kwargs=kwargs,
                call_type=call_type,
            ):
                if (
                    "complete_response" in kwargs
                    and kwargs["complete_response"] is True
                    and not isinstance(result, Awaitable)
                ):
                    chunks = []
                    for idx, chunk in enumerate(result):
                        chunks.append(chunk)
                    return litellm.stream_chunk_builder(chunks, messages=kwargs.get("messages", None))
                else:
                    return result

            return result

        # Prints Exactly what was passed to litellm function - don't execute any logic here - it should just print
        print_args_passed_to_litellm(original_function, args, kwargs)
        start_time: Final = datetime.datetime.now()
        result = None
        logging_obj: LiteLLMLoggingObject | None = kwargs.get("litellm_logging_obj", None)

        # only set litellm_call_id if its not in kwargs
        if "litellm_call_id" not in kwargs:
            kwargs["litellm_call_id"] = str(uuid.uuid4())

        model: Final[str | None] = args[0] if len(args) > 0 else kwargs.get("model", None)

        try:
            if logging_obj is None:
                logging_obj, kwargs = function_setup(
                    call_type, rules_obj, start_time, *args, is_async_call=False, **kwargs
                )

            # Type assertion: logging_obj is guaranteed to be non-None after function_setup
            assert logging_obj is not None, "logging_obj should not be None after function_setup"
            signature_free_messages: Final = _signature_free_call_messages(
                call_type, _OPAQUE_VALUE.validate_python(model), _OPAQUE_VALUE.validate_python(kwargs)
            )
            if signature_free_messages is not None:
                kwargs["messages"] = signature_free_messages

            ## LOAD CREDENTIALS
            kwargs.update(_sync_named_credential_updates(kwargs, call_type))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # kwargs is the untyped request dict
            from litellm.llms.github_copilot.per_user_auth import attach_github_copilot_user_session

            attach_github_copilot_user_session(kwargs)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
            kwargs["litellm_logging_obj"] = logging_obj
            LLMCachingHandler: Final = _get_cached_llm_caching_handler()
            _llm_caching_handler: Final[LLMCachingHandler] = LLMCachingHandler(
                original_function=original_function,
                request_kwargs=kwargs,
                start_time=start_time,
            )
            logging_obj.llm_caching_handler = _llm_caching_handler

            # [OPTIONAL] CHECK BUDGET
            if litellm.max_budget:
                if litellm._current_cost > litellm.max_budget:
                    raise BudgetExceededError(
                        current_cost=litellm._current_cost,
                        max_budget=litellm.max_budget,
                    )

            # [OPTIONAL] CHECK MAX RETRIES / REQUEST
            if max_retries_per_request_hit(kwargs, litellm.num_retries_per_request):
                raise Exception("Max retries per request hit!")

            # [OPTIONAL] CHECK CACHE
            print_verbose(
                f"SYNC kwargs[caching]: {kwargs.get('caching', False)}; litellm.cache: {litellm.cache}; kwargs.get('cache')['no-cache']: {({} if kwargs.get('cache') is None else kwargs['cache']).get('no-cache', False)}"
            )
            if (
                (kwargs.get("caching", None) is None and litellm.cache is not None)
                or kwargs.get("caching", False) is True
            ) and not any(
                kwargs.get(flag) is True for flag in _ASYNC_CALL_FLAGS
            ):  # allow users to control returning cached responses from the completion function
                # checking cache
                verbose_logger.debug("INSIDE CHECKING SYNC CACHE")
                caching_handler_response: Final[CachingHandlerResponse] = _llm_caching_handler.sync_get_cache(
                    model=model or "",
                    original_function=original_function,
                    logging_obj=logging_obj,
                    start_time=start_time,
                    call_type=call_type,
                    kwargs=kwargs,
                    args=args,
                )

                if caching_handler_response.cached_result is not None:
                    verbose_logger.debug("Cache hit!")
                    return caching_handler_response.cached_result

            clamp_max_tokens(model, args, kwargs, call_type)
            # MODEL CALL
            try:
                kwargs.update(_sync_call_oauth_credential_updates(original_function, args, kwargs, call_type))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # kwargs is the untyped request dict
                with retrying_call(retries_itself=retries_itself):
                    result = original_function(*args, **kwargs)
                    open_fallback_attempt_stream(kwargs, result)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
            except Exception as deployment_error:
                attempt_error: Final = first_output_miss_or(deployment_error)
                report_failed_sync_fallback_attempt(kwargs, call_type, attempt_error)
                if attempt_error is deployment_error:
                    raise
                raise attempt_error from deployment_error
            end_time = datetime.datetime.now()
            if _returns_requested_stream(kwargs, call_type, result) or _is_converted_stream_result(result):
                if "complete_response" in kwargs and kwargs["complete_response"] is True:
                    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

                    chunks = []
                    for idx, chunk in enumerate(result):
                        chunks.append(chunk)
                    assembly_chunks: Final = (
                        result.chunks
                        if isinstance(result, CustomStreamWrapper)
                        and result.custom_llm_provider == LlmProviders.BEDROCK.value
                        and any(chunk.choices for chunk in result.chunks)
                        else chunks
                    )
                    return litellm.stream_chunk_builder(assembly_chunks, messages=kwargs.get("messages", None))
                else:
                    logging_obj.stream = True
                    logging_obj.model_call_details["stream"] = True
                    if call_type == CallTypes.transcription.value and isinstance(result, openai.Stream):
                        from litellm.litellm_core_utils.audio_utils.transcription_streaming import (
                            litellm_exception_mapper,
                            wrap_transcription_stream,
                        )

                        result = wrap_transcription_stream(
                            result, logging_obj, start_time, litellm_exception_mapper(logging_obj.model_call_details)
                        )
                    # RETURN RESULT
                    update_response_metadata: _ResponseMetadataUpdater = litellm_utils.update_response_metadata
                    update_response_metadata(
                        result=result,
                        logging_obj=logging_obj,
                        model=model,
                        kwargs=kwargs,
                        start_time=start_time,
                        end_time=end_time,
                    )
                    return result
            elif (
                "acompletion" in kwargs
                and kwargs["acompletion"] is True
                or "aembedding" in kwargs
                and kwargs["aembedding"] is True
                or "aimg_generation" in kwargs
                and kwargs["aimg_generation"] is True
                or "atranscription" in kwargs
                and kwargs["atranscription"] is True
                or "aspeech" in kwargs
                and kwargs["aspeech"] is True
                or asyncio.iscoroutine(result)
            ):
                return result

            ### POST-CALL RULES ###
            post_call_processing(
                original_response=result,
                model=model or None,
                optional_params=kwargs,
                original_function=original_function,
                rules_obj=rules_obj,
            )
            checked_result: Final = checked_fallback_attempt(kwargs, call_type, result)

            # [OPTIONAL] ADD TO CACHE
            _llm_caching_handler.sync_set_cache(
                result=checked_result,
                args=args,
                kwargs=kwargs,
            )

            _update_response_metadata: Final[_ResponseMetadataUpdater] = litellm_utils.update_response_metadata
            _update_response_metadata(
                result=checked_result,
                logging_obj=logging_obj,
                model=model,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
            )

            # LOG SUCCESS - handle streaming success logging in the _next_ object, remove `handle_success` once it's deprecated
            verbose_logger.info("Wrapper: Completed Call, calling success_handler")
            executor: Final[BoundedLoggingThreadPoolExecutor] = litellm_utils.executor
            unread_speech: Final = _unread_speech_upstream(
                checked_result, call_type, "stream" in kwargs and kwargs["stream"] is True
            )
            logged_by_fallback_attempt: Final = call_type == CallTypes.completion.value and uses_fallbacks(kwargs)
            if unread_speech is not None and isinstance(unread_speech.stream, httpx.SyncByteStream):
                unread_speech.stream = OnEndSyncByteStream(
                    unread_speech.stream,
                    _speech_stream_error_mapper(model, logging_obj),
                    _sync_speech_end_logger(
                        logging_obj=logging_obj,
                        result=checked_result,
                        start_time=start_time,
                        is_litellm_internal_call=is_internal_call.get(),
                        executor=executor,
                    ),
                )
            elif not is_internal_call.get() and not logged_by_fallback_attempt:
                _schedule_sync_success_logging(logging_obj, checked_result, start_time, end_time, executor)
            # RETURN RESULT
            return checked_result
        except Exception as e:
            _close_unread_speech_sync(result, call_type, "stream" in kwargs and kwargs["stream"] is True)
            if call_type == CallTypes.completion.value:
                num_retries, _ = _get_wrapper_num_retries(kwargs=kwargs, exception=e, reads_global=reads_global)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
                context_window_fallback_dict: Final = kwargs.get("context_window_fallback_dict", {})

                is_completion_litellm_router_call: Final = _is_litellm_router_call(kwargs)
                if (
                    num_retries
                    and not is_completion_litellm_router_call
                    and not is_agentic_followup_failure(e)
                    and not is_resent_failure(e)
                    and isinstance(e, (openai.APIError, openai.Timeout, openai.APIConnectionError))
                ):  # only enter this if call is not from litellm router/proxy. router has it's own logic for retrying
                    kwargs["num_retries"] = num_retries
                    if importlib.util.find_spec("tenacity") is not None:
                        return litellm.completion_with_retries(*args, **kwargs)
                    verbose_logger.warning(_SYNC_RETRIES_NEED_TENACITY)
                if (
                    isinstance(e, litellm.exceptions.ContextWindowExceededError)
                    and context_window_fallback_dict
                    and model in context_window_fallback_dict
                    and not is_completion_litellm_router_call
                ):
                    if len(args) > 0:
                        args[0] = context_window_fallback_dict[model]
                    else:
                        kwargs["model"] = context_window_fallback_dict[model]
                    return original_function(*args, **kwargs)
            elif call_type == CallTypes.responses.value:
                num_retries, _ = _get_wrapper_num_retries(kwargs=kwargs, exception=e, reads_global=reads_global)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict

                is_responses_litellm_router_call: Final = _is_litellm_router_call(kwargs)
                if (
                    num_retries
                    and not is_responses_litellm_router_call
                    and not is_agentic_followup_failure(e)
                    and not is_resent_failure(e)
                    and not isinstance(e, litellm.exceptions.UnresolvablePreviousResponseError)
                ):  # only enter this if call is not from litellm router/proxy. router has it's own logic for retrying
                    if (
                        isinstance(e, openai.APIError)
                        or isinstance(e, openai.Timeout)
                        or isinstance(e, openai.APIConnectionError)
                    ):
                        kwargs["num_retries"] = num_retries
                        if importlib.util.find_spec("tenacity") is not None:
                            return litellm.responses_with_retries(*args, **kwargs)
                        verbose_logger.warning(_SYNC_RETRIES_NEED_TENACITY)
            traceback_exception: Final = traceback.format_exc()
            end_time = datetime.datetime.now()

            # LOG FAILURE - handle streaming failure logging in the _next_ object, remove `handle_failure` once it's deprecated
            if logging_obj and not is_resent_failure(e):
                logging_obj.failure_handler(
                    e, traceback_exception, start_time, end_time
                )  # DO NOT MAKE THREADED - router retry fallback relies on this!
            raise e

    @wraps(original_function)
    @_async_subscription_first
    async def wrapper_async(*args, **kwargs):
        print_args_passed_to_litellm(original_function, args, kwargs)
        start_time: Final = datetime.datetime.now()
        apply_best_effort_alias(cast("dict[str, object]", kwargs))  # cast-ok: Python keyword names are strings
        call_type: Final = _get_call_type_from_public_name(original_function.__name__)
        reads_global, retries_itself = _retry_ownership(call_type, kwargs)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
        result = None
        _update_response_metadata: Final[_ResponseMetadataUpdater] = litellm_utils.update_response_metadata
        logging_obj: LiteLLMLoggingObject | None = kwargs.get("litellm_logging_obj", None)
        LLMCachingHandler: Final = _get_cached_llm_caching_handler()
        _llm_caching_handler: Final[LLMCachingHandler] = LLMCachingHandler(
            original_function=original_function,
            request_kwargs=kwargs,
            start_time=start_time,
        )
        # only set litellm_call_id if its not in kwargs
        if "litellm_call_id" not in kwargs:
            kwargs["litellm_call_id"] = str(uuid.uuid4())

        model: Final[str | None] = args[0] if len(args) > 0 else kwargs.get("model", None)
        is_completion_with_fallbacks: Final = bool(kwargs.get("fallbacks"))
        kwargs.pop("_is_litellm_internal_call", None)  # discard if injected
        _is_litellm_internal_call: Final = is_internal_call.get()
        _deployment_call_end_time: datetime.datetime | None = None

        try:
            if logging_obj is None:
                logging_obj, kwargs = function_setup(call_type, rules_obj, start_time, *args, **kwargs)

            # Type assertion: logging_obj is guaranteed to be non-None after function_setup
            assert logging_obj is not None, "logging_obj should not be None after function_setup"
            signature_free_messages: Final = _signature_free_call_messages(
                call_type, _OPAQUE_VALUE.validate_python(model), _OPAQUE_VALUE.validate_python(kwargs)
            )
            if signature_free_messages is not None:
                kwargs["messages"] = signature_free_messages
            if not _is_litellm_internal_call:
                bind_budget_reservation_to_callbacks(logging_obj.litellm_params)

            kwargs["litellm_logging_obj"] = logging_obj
            modified_kwargs: Final = await async_pre_call_deployment_hook(kwargs, call_type, include_v2=True)
            transcription_runs_unstreamed: Final = _transcription_runs_unstreamed(call_type, kwargs, modified_kwargs)
            if modified_kwargs is not None:
                kwargs = modified_kwargs

            # Sync logging_obj.stream after deployment hooks (they may convert it).
            _hook_stream: Final = kwargs.get("stream")
            if (
                _hook_stream is not None
                and logging_obj.stream != _hook_stream
                and call_type not in _NEVER_STREAMING_CALL_TYPES
            ):
                logging_obj.stream = _hook_stream

            kwargs["litellm_logging_obj"] = logging_obj
            ## LOAD CREDENTIALS
            kwargs.update(await _named_credential_updates(kwargs, call_type))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # kwargs is the untyped request dict
            from litellm.llms.github_copilot.per_user_auth import (
                aattach_github_copilot_user_session,
                github_copilot_shared_login_api_base,
            )

            await aattach_github_copilot_user_session(kwargs)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
            logging_obj.llm_caching_handler = _llm_caching_handler
            # [OPTIONAL] CHECK BUDGET
            if litellm.max_budget:
                if litellm._current_cost > litellm.max_budget:
                    raise BudgetExceededError(
                        current_cost=litellm._current_cost,
                        max_budget=litellm.max_budget,
                    )

            # [OPTIONAL] CHECK CACHE
            if is_debugging_on():
                print_verbose(
                    f"ASYNC kwargs[caching]: {kwargs.get('caching', False)}; litellm.cache: {litellm.cache}; kwargs.get('cache'): {kwargs.get('cache', None)}"
                )
            _caching_handler_response: CachingHandlerResponse | None = await _llm_caching_handler.async_get_cache(
                model=model or "",
                original_function=original_function,
                logging_obj=logging_obj,
                start_time=start_time,
                call_type=call_type,
                kwargs=kwargs,
                args=args,
            )

            if _caching_handler_response is not None:
                if (
                    _caching_handler_response.cached_result is not None
                    and _caching_handler_response.final_embedding_cached_response is None
                ):
                    if _is_converted_stream_result(_caching_handler_response.cached_result):
                        logging_obj.stream = True
                        logging_obj.model_call_details["stream"] = True
                    return _cached_text_completion_stream(
                        _replayed_when_run_unstreamed(
                            _caching_handler_response.cached_result, transcription_runs_unstreamed
                        ),
                        call_type,
                        modified_kwargs,
                    )

                elif _caching_handler_response.embedding_all_elements_cache_hit is True:
                    return _caching_handler_response.final_embedding_cached_response

            if _llm_caching_handler.preset_cache_key is not None:
                logging_obj.litellm_params["preset_cache_key"] = _llm_caching_handler.preset_cache_key

            clamp_max_tokens(model, args, kwargs, call_type)

            # MODEL CALL
            call_kwargs: Final = (
                {
                    **kwargs,
                    "input": _caching_handler_response.embedding_uncached_input,
                    **(
                        {"extra_body": _caching_handler_response.embedding_uncached_extra_body}
                        if "extra_body" in kwargs
                        else {}
                    ),
                }
                if _caching_handler_response is not None
                and _caching_handler_response.embedding_uncached_input is not None
                else kwargs
            )
            try:
                oauth_updates: Final = await _call_oauth_credential_updates(original_function, args, kwargs, call_type)  # pyright: ignore[reportUnknownArgumentType]  # the wrapped function and its arguments are untyped
                async with github_copilot_shared_login_api_base(kwargs, model, call_type):  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
                    with retrying_call(retries_itself=retries_itself):
                        result = await original_function(
                            *args, **(call_kwargs if not oauth_updates else {**call_kwargs, **oauth_updates})
                        )
                        await aopen_fallback_attempt_stream(call_kwargs, result)  # pyright: ignore[reportUnknownArgumentType]  # kwargs is the untyped request dict
            except Exception as deployment_error:
                _deployment_call_end_time = datetime.datetime.now()  # noqa: DTZ005  # matches the naive datetimes this whole function already times start_time/end_time with
                try:
                    await async_post_call_failure_deployment_hook(
                        request_data=call_kwargs,
                        exception=deployment_error,
                        call_type=call_type,
                        include_v2=True,
                    )
                except asyncio.CancelledError:
                    raise
                except BaseException:  # noqa: S110, BLE001  # a failing hook must never replace the real deployment failure, so there is nothing to do with what it raises
                    pass
                raise
            end_time = datetime.datetime.now()

            streaming_requested: Final = _returns_requested_stream(kwargs, call_type, result)
            if streaming_requested or _is_converted_stream_result(result):
                logging_obj.stream = True
                logging_obj.model_call_details["stream"] = True
                if not streaming_requested:
                    await _run_success_deployment_hook_on_converted_chat_stream(
                        result=result, request_data=kwargs, call_type=call_type
                    )
                if "complete_response" in kwargs and kwargs["complete_response"] is True:
                    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

                    bedrock_stream: Final = (
                        result
                        if isinstance(result, CustomStreamWrapper)
                        and result.custom_llm_provider == LlmProviders.BEDROCK.value
                        else None
                    )
                    streamed_chunks: Final = (
                        [chunk async for chunk in bedrock_stream] if bedrock_stream is not None else list(result)
                    )
                    assembly_chunks: Final = (
                        bedrock_stream.chunks
                        if bedrock_stream is not None and any(chunk.choices for chunk in bedrock_stream.chunks)
                        else streamed_chunks
                    )
                    return litellm.stream_chunk_builder(assembly_chunks, messages=kwargs.get("messages", None))
                else:
                    if call_type == CallTypes.atranscription.value and isinstance(result, openai.AsyncStream):
                        from litellm.litellm_core_utils.audio_utils.transcription_streaming import (
                            litellm_exception_mapper,
                            wrap_transcription_stream,
                        )

                        result = wrap_transcription_stream(
                            result, logging_obj, start_time, litellm_exception_mapper(logging_obj.model_call_details)
                        )
                    _update_response_metadata(
                        result=result,
                        logging_obj=logging_obj,
                        model=model,
                        kwargs=kwargs,
                        start_time=start_time,
                        end_time=end_time,
                    )
                    return _llm_caching_handler.wrap_streaming_result_for_cache(
                        result=result,
                        call_type=call_type,
                    )
            elif call_type in (CallTypes.arealtime.value, CallTypes.aresponses_websocket.value):
                return result
            mark_attempt_answered(logging_obj.litellm_call_id)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # function_setup returns the logger untyped
            ### POST-CALL RULES ###
            post_call_processing(
                original_response=result,
                model=model,
                optional_params=call_kwargs,
                original_function=original_function,
                rules_obj=rules_obj,
            )
            _call_type_enum: Final = _DEPLOYMENT_HOOK_CALL_TYPES.get(call_type)
            if _call_type_enum is not None:
                result = await async_post_call_success_deployment_hook(
                    request_data=_guardrail_view_of_requested_stream(call_kwargs)
                    if transcription_runs_unstreamed
                    else call_kwargs,
                    response=result,
                    call_type=_call_type_enum,
                    include_v2=True,
                )

            ## Add response to cache
            await _llm_caching_handler.async_set_cache(
                result=result,
                original_function=original_function,
                kwargs=call_kwargs,
                args=args,
            )

            # REBUILD EMBEDDING CACHING
            if (
                isinstance(result, EmbeddingResponse)
                and _caching_handler_response is not None
                and _caching_handler_response.final_embedding_cached_response is not None
            ):
                dispatch_success_logging(
                    logging_obj=logging_obj,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    is_completion_with_fallbacks=is_completion_with_fallbacks,
                    is_litellm_internal_call=_is_litellm_internal_call,
                )
                return _llm_caching_handler.combine_cached_embedding_response_with_api_result(
                    _caching_handler_response=_caching_handler_response,
                    embedding_response=result,
                    start_time=start_time,
                    end_time=end_time,
                )

            _update_response_metadata(
                result=result,
                logging_obj=logging_obj,
                model=model,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
            )
            unread_speech: Final = _unread_speech_upstream(
                result, call_type, "stream" in kwargs and kwargs["stream"] is True
            )
            if unread_speech is not None and isinstance(unread_speech.stream, httpx.AsyncByteStream):
                unread_speech.stream = OnEndAsyncByteStream(
                    unread_speech.stream,
                    _speech_stream_error_mapper(model, logging_obj),
                    _async_speech_end_logger(
                        logging_obj=logging_obj,
                        result=result,
                        start_time=start_time,
                        is_completion_with_fallbacks=is_completion_with_fallbacks,
                        is_litellm_internal_call=_is_litellm_internal_call,
                    ),
                )
            else:
                dispatch_success_logging(
                    logging_obj=logging_obj,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    is_completion_with_fallbacks=is_completion_with_fallbacks,
                    is_litellm_internal_call=_is_litellm_internal_call,
                )

            return _replayed_when_run_unstreamed(result, transcription_runs_unstreamed)
        except Exception as e:
            traceback_exception: Final = traceback.format_exc()
            await _close_unread_speech(result, call_type, "stream" in kwargs and kwargs["stream"] is True)
            # Reuse the timestamp taken right when the deployment call itself failed, before
            # the failure hook ran, so a slow callback doesn't inflate the reported duration.
            end_time = _deployment_call_end_time if _deployment_call_end_time is not None else datetime.datetime.now()  # noqa: DTZ005  # matches the naive datetimes this whole function already times start_time/end_time with
            if logging_obj and not _is_litellm_internal_call and not is_resent_failure(e):
                unbind_budget_reservation_from_callbacks(logging_obj.litellm_params)
                try:
                    logging_obj.failure_handler(
                        e, traceback_exception, start_time, end_time, for_async_request=True
                    )  # DO NOT MAKE THREADED - router retry fallback relies on this!
                except Exception as e:
                    raise e
                try:
                    await logging_obj.async_failure_handler(e, traceback_exception, start_time, end_time)
                except Exception as e:
                    raise e

            retry_call_type: Final = _get_call_type_from_public_name(original_function.__name__)

            async def retried_function(
                *retry_args: object,
                **retry_kwargs: object,  # kwargs-ok: forwards the retried call unchanged
            ) -> object:
                from litellm.llms.github_copilot.per_user_auth import github_copilot_shared_login_api_base as pinned

                retry_model: Final = retry_kwargs.get("model", retry_args[0] if retry_args else None)
                async with pinned(retry_kwargs, retry_model, retry_call_type):
                    with retrying_call(retries_itself=True):
                        retried: Final = await original_function(*retry_args, **retry_kwargs)  # pyright: ignore[reportUnknownVariableType]  # original_function is the untyped wrapped callable
                        await aopen_fallback_attempt_stream(retry_kwargs, retried)  # pyright: ignore[reportUnknownArgumentType]  # original_function is the untyped wrapped callable
                        return retried  # pyright: ignore[reportUnknownVariableType]  # original_function is the untyped wrapped callable

            num_retries, kwargs = _get_wrapper_num_retries(kwargs=kwargs, exception=e, reads_global=reads_global)
            if retry_call_type == CallTypes.acompletion.value:
                context_window_fallback_dict: Final = kwargs.get("context_window_fallback_dict")

                is_acompletion_litellm_router_call: Final = _is_litellm_router_call(kwargs)

                if (
                    num_retries
                    and not is_acompletion_litellm_router_call
                    and not isinstance(e, ImportError)
                    and not is_agentic_followup_failure(e)
                    and not is_resent_failure(e)
                ):  # only enter this if call is not from litellm router/proxy. router has it's own logic for retrying
                    try:
                        kwargs["num_retries"] = num_retries
                        kwargs["original_function"] = retried_function
                        if isinstance(e, openai.RateLimitError):  # rate limiting specific error
                            kwargs["retry_strategy"] = "exponential_backoff_retry"
                        elif isinstance(e, openai.APIError):  # generic api error
                            kwargs["retry_strategy"] = "constant_retry"
                        result = await litellm.acompletion_with_retries(*args, **kwargs)
                    except Exception as retry_error:
                        if is_resent_failure(retry_error):
                            raise
                    else:
                        return result
                elif (
                    isinstance(e, litellm.exceptions.ContextWindowExceededError)
                    and context_window_fallback_dict
                    and json_contains(context_window_fallback_dict, model)
                    and not is_acompletion_litellm_router_call
                ):
                    if len(args) > 0:
                        args[0] = subscript(context_window_fallback_dict, model)
                    else:
                        kwargs["model"] = subscript(context_window_fallback_dict, model)
                    result = await retried_function(*args, **kwargs)  # pyright: ignore[reportUnknownArgumentType]  # args is the untyped request tuple
                    return result
            elif retry_call_type == CallTypes.aresponses.value:
                is_aresponses_litellm_router_call: Final = _is_litellm_router_call(kwargs)

                if (
                    num_retries
                    and not is_aresponses_litellm_router_call
                    and not isinstance(e, ImportError)
                    and not is_agentic_followup_failure(e)
                    and not is_resent_failure(e)
                    and not isinstance(e, litellm.exceptions.UnresolvablePreviousResponseError)
                ):  # only enter this if call is not from litellm router/proxy. router has it's own logic for retrying
                    try:
                        kwargs["num_retries"] = num_retries
                        kwargs["original_function"] = retried_function
                        if isinstance(e, openai.RateLimitError):  # rate limiting specific error
                            kwargs["retry_strategy"] = "exponential_backoff_retry"
                        elif isinstance(e, openai.APIError):  # generic api error
                            kwargs["retry_strategy"] = "constant_retry"
                        result = await litellm.aresponses_with_retries(*args, **kwargs)
                    except Exception as retry_error:
                        if is_resent_failure(retry_error):
                            raise
                    else:
                        return result

            deployment_num_retries: Final = kwargs.get("num_retries")
            if deployment_num_retries is not None:
                setattr(e, "num_retries", deployment_num_retries)

            timeout: Final = _get_wrapper_timeout(kwargs=kwargs)
            setattr(e, "timeout", timeout)
            raise e

        finally:
            # Restore trace_id/session_id contextvars to their pre-call value once
            # this call (in this asyncio Task) is fully done - see
            # request_correlation_in_logs. Unlike wrapper()'s sync path, it's safe to
            # skip restoring when returning a stream: each async call already runs in
            # its own Task with its own copy of the contextvars (asyncio.create_task
            # copies context at creation), so leaving this Task's own view "open"
            # while the caller iterates the stream can only affect that one Task -
            # never a different, unrelated future request, since Tasks (unlike a
            # thread pool's worker threads) are never recycled across requests. The
            # corresponding terminal handler (async_success_handler) restores it once
            # streaming genuinely finishes; aclose()/__del__ cover early termination.
            if not _is_streaming_response_for_correlation(result):
                _restore_correlation_context_if_supported(logging_obj)

    get_coroutine_checker: Final = litellm_utils.get_coroutine_checker
    is_coroutine: Final = get_coroutine_checker().is_async_callable(_OPAQUE_VALUE.validate_python(original_function))

    # Return the appropriate wrapper based on the original function type
    if is_coroutine:
        return wrapper_async
    else:
        return wrapper


def _is_async_request(
    kwargs: Mapping[str, object] | None,
    is_pass_through: bool = False,
) -> bool:
    """
    Returns True if the call type is an internal async request.

    eg. litellm.acompletion, litellm.aimage_generation, litellm.acreate_batch, litellm._arealtime

    Args:
        kwargs (dict): The kwargs passed to the litellm function
        is_pass_through (bool): Whether the call is a pass-through call. By default all pass through calls are async.
    """
    if kwargs is None:
        return False
    if (
        kwargs.get("acompletion", False) is True
        or kwargs.get("aembedding", False) is True
        or kwargs.get("aimg_generation", False) is True
        or kwargs.get("amoderation", False) is True
        or kwargs.get("atext_completion", False) is True
        or kwargs.get("atranscription", False) is True
        or kwargs.get("arerank", False) is True
        or kwargs.get("_arealtime", False) is True
        or kwargs.get("acreate_batch", False) is True
        or kwargs.get("acreate_fine_tuning_job", False) is True
        or kwargs.get("aresponses", False) is True
        or is_pass_through is True
    ):
        return True
    return False


_STREAMING_CALL_TYPES: Final = frozenset(
    {
        CallTypes.generate_content_stream,
        CallTypes.agenerate_content_stream,
        CallTypes.generate_content_stream.value,
        CallTypes.agenerate_content_stream.value,
    }
)

_SPEECH_CALL_TYPES: Final = frozenset(
    {
        CallTypes.speech,
        CallTypes.aspeech,
        CallTypes.speech.value,
        CallTypes.aspeech.value,
    }
)

_NEVER_STREAMING_CALL_TYPES: Final = _SPEECH_CALL_TYPES | frozenset(
    {
        CallTypes.extraction,
        CallTypes.aextraction,
        CallTypes.extraction.value,
        CallTypes.aextraction.value,
    }
)

_IMAGE_STREAMING_CALL_TYPES: Final = frozenset(
    {
        CallTypes.image_generation.value,
        CallTypes.aimage_generation.value,
        CallTypes.image_edit.value,
        CallTypes.aimage_edit.value,
    }
)

_RESULT_DECIDES_STREAMING_CALL_TYPES: Final = (
    frozenset({"get_responses", "aget_responses"}) | _IMAGE_STREAMING_CALL_TYPES
)


def _is_streaming_request(
    kwargs: dict[str, object],
    call_type: CallTypes | str,
) -> bool:
    """
    Returns True if the call type is a streaming request.
    Returns True if:
        - if "stream=True" in kwargs  (litellm chat completion, litellm text completion, litellm messages)
        - if call_type is generate_content_stream or agenerate_content_stream (litellm google genai)

    Speech and extraction are excluded. Extraction never streams, and "stream=True" on speech asks
    for the audio bytes to be forwarded as they arrive while the return value is still a single
    response object, so both are logged like any other non-streaming call.
    """
    if call_type in _NEVER_STREAMING_CALL_TYPES or call_type in _RESULT_DECIDES_STREAMING_CALL_TYPES:
        return False
    if "stream" in kwargs and kwargs["stream"] is True:
        return True
    return call_type in _STREAMING_CALL_TYPES


_SchemaT = TypeVar("_SchemaT", bound=JsonValue)


def select_tokenizer(model: str, custom_tokenizer: CustomHuggingfaceTokenizer | None = None) -> SelectTokenizerResponse:
    if custom_tokenizer is not None:
        return _select_custom_tokenizer_helper(
            identifier=custom_tokenizer["identifier"],
            revision=custom_tokenizer["revision"],
            auth_token=custom_tokenizer["auth_token"],
            backend=_huggingface_tokenizer_backend(),
        )
    return _select_tokenizer_helper(model=model)


_select_tokenizer = select_tokenizer


def _huggingface_tokenizer_backend() -> Decision:
    """The backend `tokenizer_dispatch.from_str` / `from_pretrained` will select right now.

    Cached HuggingFace tokenizers are keyed on it, so flipping `LITELLM_RUST` or
    `litellm.rust(...)` reaches a fresh object instead of the other backend's."""
    return decision(tokenizer_dispatch.HUGGINGFACE_CONTEXT)


@lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)
def _select_custom_tokenizer_helper(
    identifier: str, revision: str, auth_token: str | None, backend: Decision
) -> SelectTokenizerResponse:
    verbose_logger.debug("Loading custom HuggingFace tokenizer %s (revision %s)", identifier, revision)
    return create_pretrained_tokenizer(identifier=identifier, revision=revision, auth_token=auth_token)


def _select_tokenizer_helper(model: str) -> SelectTokenizerResponse:
    if litellm.disable_hf_tokenizer_download is True:
        return _return_openai_tokenizer(model)

    try:
        result: Final = _return_huggingface_tokenizer(model)
        if result is not None and not isinstance(result, _HuggingFaceTokenizerLoadFailure):
            return result
    except Exception as e:
        from litellm.rust_bridge.fork_guard import ForkedAfterRustRuntimeStarted, ProcessReservedForForking

        if isinstance(e, (ForkedAfterRustRuntimeStarted, ProcessReservedForForking)):
            raise
        _warn_huggingface_tokenizer_fallback(model, str(e))

    # default - tiktoken
    return _return_openai_tokenizer(model)


def _return_openai_tokenizer(model: str) -> SelectTokenizerResponse:
    return {"type": "openai_tokenizer", "tokenizer": get_openai_tokenizer_encoding(model)}


def uses_anthropic_tokenizer(model: str) -> bool:
    return model in litellm.anthropic_models and "claude-3" not in model


HuggingFaceTokenizerKind = Literal["cohere", "anthropic", "deepseek", "llama2", "llama3"]

_DEEPSEEK_TOKENIZER_MODEL: Final = re.compile(
    r"deepseek[-_.](?:chat[-_.])?v[34]|(?:^|/)deepseek-(?:chat|reasoner|flash)(?::free)?$", re.IGNORECASE
)

_BUNDLED_TOKENIZER_LOAD_LOCKS: Final[Mapping[HuggingFaceTokenizerKind, threading.Lock]] = MappingProxyType(
    {"anthropic": threading.Lock(), "deepseek": threading.Lock()}
)


_HUGGINGFACE_TOKENIZER_DOWNLOADS_ALLOWED: Final[ContextVar[bool]] = ContextVar(
    "litellm_huggingface_tokenizer_downloads_allowed", default=True
)


@contextmanager
def without_huggingface_tokenizer_downloads() -> Generator[None]:
    """Count with a tokenizer already in memory or tiktoken, never waiting on a Hugging Face download"""
    token: Final = _HUGGINGFACE_TOKENIZER_DOWNLOADS_ALLOWED.set(False)
    try:
        yield
    finally:
        _HUGGINGFACE_TOKENIZER_DOWNLOADS_ALLOWED.reset(token)


def huggingface_tokenizer_kind(model: str) -> HuggingFaceTokenizerKind | None:
    """Which HuggingFace tokenizer `token_counter` selects for a model; `None` means tiktoken."""
    if model in litellm.cohere_models and "command-r" in model:
        return "cohere"
    if uses_anthropic_tokenizer(model):
        return "anthropic"
    if _DEEPSEEK_TOKENIZER_MODEL.search(model):
        return "deepseek"
    if "llama-2" in model.lower() or "replicate" in model.lower():
        return "llama2"
    if "llama-3" in model.lower():
        return "llama3"
    return None


@dataclass(frozen=True, slots=True)
class _HuggingFaceTokenizerLoaded:
    tokenizer: HuggingFace


@dataclass(frozen=True, slots=True)
class _HuggingFaceTokenizerLoadFailure:
    reason: str
    retry_at: float
    retry_pid: int | None = None


_HuggingFaceTokenizerKey: TypeAlias = tuple[HuggingFaceTokenizerKind, Decision]
_HuggingFaceTokenizerLoadOutcome: TypeAlias = _HuggingFaceTokenizerLoaded | _HuggingFaceTokenizerLoadFailure


def _start_in_thread_joined_at_exit(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="litellm-huggingface-tokenizer-retry", daemon=False).start()


@dataclass(slots=True)
class _HuggingFaceTokenizerLoadOutcomes:
    clock: Callable[[], float] = time.monotonic
    start_retry: Callable[[Callable[[], None]], None] = _start_in_thread_joined_at_exit
    pid: Callable[[], int] = os.getpid
    lock: threading.Lock = field(default_factory=threading.Lock)
    by_tokenizer: Mapping[_HuggingFaceTokenizerKey, _HuggingFaceTokenizerLoadOutcome] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def known(
        self, key: _HuggingFaceTokenizerKey, retry_when_due: Callable[[], None]
    ) -> _HuggingFaceTokenizerLoadOutcome | None:
        with self.lock:
            known: Final = self.by_tokenizer.get(key)
            if (
                not isinstance(known, _HuggingFaceTokenizerLoadFailure)
                or known.retry_pid == self.pid()
                or self.clock() < known.retry_at
            ):
                return known
            retrying: Final = replace(known, retry_pid=self.pid())
            self._remember(key, retrying)
        try:
            self.start_retry(retry_when_due)
        except RuntimeError as error:
            return self.remember_failed_retry(key, str(error))
        return retrying

    def remember_loaded(self, key: _HuggingFaceTokenizerKey, tokenizer: HuggingFace) -> _HuggingFaceTokenizerLoaded:
        loaded: Final = _HuggingFaceTokenizerLoaded(tokenizer)
        with self.lock:
            self._remember(key, loaded)
        return loaded

    def remember_first_failure(self, key: _HuggingFaceTokenizerKey, reason: str) -> _HuggingFaceTokenizerLoadOutcome:
        with self.lock:
            known: Final = self.by_tokenizer.get(key)
            if known is not None:
                return known
            failure: Final = self._failure(reason)
            self._remember(key, failure)
            return failure

    def remember_failed_retry(self, key: _HuggingFaceTokenizerKey, reason: str) -> _HuggingFaceTokenizerLoadOutcome:
        with self.lock:
            known: Final = self.by_tokenizer.get(key)
            if isinstance(known, _HuggingFaceTokenizerLoaded):
                return known
            failure: Final = self._failure(reason)
            self._remember(key, failure)
            return failure

    def end_retry(self, key: _HuggingFaceTokenizerKey) -> None:
        with self.lock:
            known: Final = self.by_tokenizer.get(key)
            if isinstance(known, _HuggingFaceTokenizerLoadFailure) and known.retry_pid is not None:
                self._remember(key, self._failure(known.reason))

    def flush_cache(self) -> None:
        with self.lock:
            self.by_tokenizer = MappingProxyType({})

    def _failure(self, reason: str) -> _HuggingFaceTokenizerLoadFailure:
        return _HuggingFaceTokenizerLoadFailure(
            reason=reason, retry_at=self.clock() + HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        )

    def _remember(self, key: _HuggingFaceTokenizerKey, outcome: _HuggingFaceTokenizerLoadOutcome) -> None:
        self.by_tokenizer = MappingProxyType({**self.by_tokenizer, key: outcome})


_HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES: Final = _HuggingFaceTokenizerLoadOutcomes()


def _warn_huggingface_tokenizer_fallback(model: str, reason: str) -> None:
    verbose_logger.warning(
        "Falling back to tiktoken for %s; token counts may be approximate. "
        "For Python Hugging Face tokenization, install tokenizers and huggingface-hub. Error: %s",
        json.dumps(redact_secrets(model)),
        json.dumps(redact_secrets(reason)),
    )


def _return_huggingface_tokenizer(
    model: str, outcomes: _HuggingFaceTokenizerLoadOutcomes = _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES
) -> SelectTokenizerResponse | _HuggingFaceTokenizerLoadFailure | None:
    kind: Final = huggingface_tokenizer_kind(model)
    if kind is None or (kind not in _BUNDLED_TOKENIZER_LOAD_LOCKS and is_offline_mode()):
        return None
    key: Final = (kind, _huggingface_tokenizer_backend())
    if (
        kind not in _BUNDLED_TOKENIZER_LOAD_LOCKS
        and not _HUGGINGFACE_TOKENIZER_DOWNLOADS_ALLOWED.get()
        and not isinstance(outcomes.by_tokenizer.get(key), _HuggingFaceTokenizerLoaded)
    ):
        return None
    with _BUNDLED_TOKENIZER_LOAD_LOCKS.get(kind, nullcontext()):
        known: Final = outcomes.known(key, partial(_retry_huggingface_tokenizer_load, model, key, outcomes))
        outcome: Final = (
            known
            if known is not None
            else _load_huggingface_tokenizer_remembering_outcome(model, key, outcomes, outcomes.remember_first_failure)
        )
    match outcome:
        case _HuggingFaceTokenizerLoaded(tokenizer=tokenizer):
            return {"type": "huggingface_tokenizer", "tokenizer": tokenizer}
        case _HuggingFaceTokenizerLoadFailure():
            return outcome


def huggingface_tokenizer_may_download(
    model: str, outcomes: _HuggingFaceTokenizerLoadOutcomes = _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES
) -> bool:
    kind: Final = huggingface_tokenizer_kind(model)
    if kind is None or kind in _BUNDLED_TOKENIZER_LOAD_LOCKS:
        return False
    return (kind, _huggingface_tokenizer_backend()) not in outcomes.by_tokenizer


def _load_huggingface_tokenizer(kind: HuggingFaceTokenizerKind) -> HuggingFace:
    match kind:
        case "cohere":
            return tokenizer_dispatch.from_pretrained("Xenova/c4ai-command-r-v01-tokenizer")
        case "anthropic":
            return tokenizer_dispatch.anthropic()
        case "deepseek":
            return tokenizer_dispatch.from_str(
                resources.files("litellm.litellm_core_utils.tokenizers")
                .joinpath("deepseek_tokenizer.json")
                .read_text(encoding="utf-8")
            )
        case "llama2":
            return tokenizer_dispatch.from_pretrained("hf-internal-testing/llama-tokenizer")
        case "llama3":
            return tokenizer_dispatch.from_pretrained("Xenova/llama-3-tokenizer")
        case _:
            assert_never(kind)


def _load_huggingface_tokenizer_remembering_outcome(
    model: str,
    key: _HuggingFaceTokenizerKey,
    outcomes: _HuggingFaceTokenizerLoadOutcomes,
    remember_failure: Callable[[_HuggingFaceTokenizerKey, str], _HuggingFaceTokenizerLoadOutcome],
) -> _HuggingFaceTokenizerLoadOutcome:
    kind, _ = key
    try:
        tokenizer: Final = _load_huggingface_tokenizer(kind)
    except Exception as error:
        from litellm.rust_bridge.fork_guard import ForkedAfterRustRuntimeStarted, ProcessReservedForForking

        if isinstance(error, (ForkedAfterRustRuntimeStarted, ProcessReservedForForking)):
            raise
        outcome: Final = remember_failure(key, str(error))
        if isinstance(outcome, _HuggingFaceTokenizerLoadFailure):
            _warn_huggingface_tokenizer_fallback(model, outcome.reason)
        return outcome
    return outcomes.remember_loaded(key, tokenizer)


def _retry_huggingface_tokenizer_load(
    model: str, key: _HuggingFaceTokenizerKey, outcomes: _HuggingFaceTokenizerLoadOutcomes
) -> None:
    try:
        _load_huggingface_tokenizer_remembering_outcome(model, key, outcomes, outcomes.remember_failed_retry)
    finally:
        outcomes.end_retry(key)


def encode(model: str = "", text: str = "", custom_tokenizer: dict | None = None):
    """
    Encodes the given text using the specified model.

    Args:
        model (str): The name of the model to use for tokenization.
        custom_tokenizer (Optional[dict]): A custom tokenizer created with the `create_pretrained_tokenizer` or `create_tokenizer` method. Must be a dictionary with a string value for `type` and Tokenizer for `tokenizer`. Default is None.
        text (str): The text to be encoded.

    Returns:
        enc: The encoded text.
    """
    tokenizer_json: Final = custom_tokenizer or select_tokenizer(model=model)
    if tokenizer_json["type"] == "openai_tokenizer":
        openai_tokenizer: Final = cast(  # cast-ok: [LIT006] caller's explicit type tag selects this interface
            "Encoding", tokenizer_json["tokenizer"]
        )
        return openai_tokenizer.encode(text, disallowed_special=())
    encoded: Final = tokenizer_json["tokenizer"].encode(text)
    return encoded.ids if hasattr(encoded, "ids") else encoded


def decode(
    model: str = "",
    tokens: Sequence[int] = (),
    custom_tokenizer: dict | None = None,
    skip_special_tokens: bool = True,
) -> str:
    """
    Decodes token ids using the selected tokenizer.

    Args:
        skip_special_tokens: For HuggingFace tokenizers, keep the historical
            LiteLLM round-trip behavior by omitting special tokens by default.
            Set to False to inspect decoded BOS/EOS tokens.
    """
    tokenizer_json: Final = custom_tokenizer or select_tokenizer(model=model)
    if tokenizer_json["type"] == "huggingface_tokenizer":
        ids: Final = strip_special_tokens(tokenizer_json["tokenizer"], tokens) if skip_special_tokens else tokens
        hf_tokenizer: Final = cast(  # cast-ok: [LIT006] caller's explicit type tag selects this interface
            "HuggingFace", tokenizer_json["tokenizer"]
        )
        return hf_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    return tokenizer_json["tokenizer"].decode(tokens)


def create_pretrained_tokenizer(identifier: str, revision: str = "main", auth_token: str | None = None):
    """
    Creates a tokenizer from an existing file on a HuggingFace repository to be used with `token_counter`.

    Args:
    identifier (str): The identifier of a Model on the Hugging Face Hub, that contains a tokenizer.json file
    revision (str, defaults to main): A branch or commit id
    auth_token (str, optional, defaults to None): An optional auth token used to access private repositories on the Hugging Face Hub

    Returns:
    dict: A dictionary with the tokenizer and its type.
    """

    tokenizer: Final = tokenizer_dispatch.from_pretrained(identifier, revision=revision, token=auth_token)
    return {"type": "huggingface_tokenizer", "tokenizer": tokenizer}


def create_tokenizer(json: str):
    """
    Creates a tokenizer from a valid JSON string for use with `token_counter`.

    Args:
    json (str): A valid JSON string representing a previously serialized tokenizer

    Returns:
    dict: A dictionary with the tokenizer and its type.
    """

    tokenizer: Final = tokenizer_dispatch.from_str(json)
    return {"type": "huggingface_tokenizer", "tokenizer": tokenizer}


def token_counter(
    model: str = "",
    custom_tokenizer: dict | SelectTokenizerResponse | None = None,
    text: str | list[str] | None = None,
    messages: Sequence | None = None,
    count_response_tokens: bool | None = False,
    tools: list[ChatCompletionToolParam] | None = None,
    tool_choice: str | Mapping[str, object] | None = None,
    use_default_image_token_count: bool | None = False,
    default_token_count: int | None = None,
) -> int:
    """
    The same as `litellm.litellm_core_utils.token_counter`.

    Kept for backwards compatibility.
    """

    #########################################################
    # Flag to disable token counter
    # We've gotten reports of this consuming CPU cycles,
    # exposing this flag to allow users to disable
    # it to confirm if this is indeed the issue
    #########################################################
    if litellm.disable_token_counter is True:
        return 0

    return get_token_counter_new()(
        model,
        custom_tokenizer,
        text,
        messages,
        count_response_tokens,
        tools,
        tool_choice,
        use_default_image_token_count,
        default_token_count,
    )


def supports_httpx_timeout(custom_llm_provider: str) -> bool:
    """
    Helper function to know if a provider implementation supports httpx timeout
    """
    supported_providers: Final = ["openai", "azure", "bedrock"]

    if custom_llm_provider in supported_providers:
        return True

    return False


def supports_system_messages(model: str, custom_llm_provider: str | None) -> bool:
    """
    Check if the given model supports system messages and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (str): The provider to be checked.

    Returns:
    bool: True if the model supports system messages, False otherwise.

    Raises:
    Exception: If the given model is not found in model_prices_and_context_window.json.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_system_messages",
    )


def supports_web_search(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports web search and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (str): The provider to be checked.

    Returns:
    bool: True if the model supports web search, False otherwise.

    Raises:
    Exception: If the given model is not found in model_prices_and_context_window.json.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_web_search",
    )


def supports_service_tier(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_service_tier",
    )


def supports_tool_search(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports provider-side tool search over deferred tools.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (str): The provider to be checked.

    Returns:
    bool: True if the model supports tool search, False otherwise.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_tool_search",
    )


def supports_url_context(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports URL context and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (str): The provider to be checked.

    Returns:
    bool: True if the model supports URL context, False otherwise.

    Raises:
    Exception: If the given model is not found in model_prices_and_context_window.json.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_url_context",
    )


def supports_continuation(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_continuation",
    )


def supports_native_streaming(model: str, custom_llm_provider: str | None) -> bool:
    """
    Check if the given model supports native streaming and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (str): The provider to be checked.

    Returns:
    bool: True if the model supports native streaming, False otherwise.

    Raises:
    Exception: If the given model is not found in model_prices_and_context_window.json.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        resolved_model, resolved_provider = resolve_model_and_provider_for_metadata(
            model=model, custom_llm_provider=custom_llm_provider
        )

        model_info: Final = get_model_info_helper(model=resolved_model, custom_llm_provider=resolved_provider)
        supports_native_streaming = model_info.get("supports_native_streaming", True)
        if supports_native_streaming is None:
            supports_native_streaming = True
        return supports_native_streaming
    except Exception as e:
        verbose_logger.debug(
            "Model not found or error in checking supports_native_streaming support. You passed model=%s, custom_llm_provider=%s. Error: %s",
            model,
            custom_llm_provider,
            e,
        )
        return False


def supports_response_schema(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model + provider supports 'response_schema' as a param.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (str): The provider to be checked.

    Returns:
    bool: True if the model supports response_schema, False otherwise.

    Does not raise error. Defaults to 'False'. Outputs logging.error.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        model, custom_llm_provider = resolve_model_and_provider_for_metadata(
            model=model, custom_llm_provider=custom_llm_provider
        )
    except Exception as e:
        verbose_logger.debug(
            "Model not found or error in checking response schema support. You passed model=%s, custom_llm_provider=%s. Error: %s",
            model,
            custom_llm_provider,
            e,
        )
        return False

    # providers that globally support response schema
    PROVIDERS_GLOBALLY_SUPPORT_RESPONSE_SCHEMA: Final = [
        litellm.LlmProviders.PREDIBASE,
        litellm.LlmProviders.FIREWORKS_AI,
        litellm.LlmProviders.LM_STUDIO,
        litellm.LlmProviders.NEBIUS,
        litellm.LlmProviders.DATABRICKS,
    ]

    if custom_llm_provider in PROVIDERS_GLOBALLY_SUPPORT_RESPONSE_SCHEMA:
        return True
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_response_schema",
    )


def supports_parallel_function_calling(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports parallel tool calls and return a boolean value.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_parallel_function_calling",
    )


def supports_function_calling(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports function calling and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (Optional[str]): The provider to be checked.

    Returns:
    bool: True if the model supports function calling, False otherwise.

    Raises:
    Exception: If the given model is not found or there's an error in retrieval.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_function_calling",
    )


def supports_tool_choice(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports `tool_choice` and return a boolean value.
    """
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_tool_choice")


def _supports_provider_info_factory(model: str, custom_llm_provider: str | None, key: str) -> Literal[True] | None:
    """
    Check if the given model supports a provider specific model info and return a boolean value.
    """

    provider_info: Final = get_provider_info(model=model, custom_llm_provider=custom_llm_provider)

    if provider_info is not None and provider_info.get(key, False) is True:
        return True
    return None


def _registered_fields(row: Mapping[str, object]) -> frozenset[str]:
    return row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset()


def supports_factory(model: str, custom_llm_provider: str | None, key: str) -> bool:
    """
    Check if the given model supports function calling and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (Optional[str]): The provider to be checked.

    Returns:
    bool: True if the model supports function calling, False otherwise.

    Raises:
    Exception: If the given model is not found or there's an error in retrieval.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider

    try:
        declared: Final = declared_authenticating_provider(model, custom_llm_provider)
        if declared is not None:
            model = model.removeprefix(f"{declared}/")
            custom_llm_provider = declared  # rebind-ok: same
        else:
            model, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model, custom_llm_provider=custom_llm_provider
            )

        model_info: Final = get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider)

        if model_info.get(key, False) is True:
            return True
        elif model_info.get(key) is None:  # don't check if 'False' explicitly set
            # Fallback: when the provider-prefixed entry (e.g.
            # "deepseek/deepseek-chat") exists but is missing a capability
            # field, check the bare model-name entry (e.g. "deepseek-chat")
            # which may carry the complete metadata.  See #20885.
            bare_model_key: Final = get_model_cost_key(model)
            if bare_model_key is not None and _reads_bare_row_capabilities(model, custom_llm_provider):
                bare_entry: Final = _get_model_info_from_model_cost(bare_model_key)
                if with_row_configs(bare_entry, registered=_registered_fields(bare_entry)).get(key, False) is True:
                    return True

            supported_by_provider = _supports_provider_info_factory(model, custom_llm_provider, key)
            if supported_by_provider is not None:
                return supported_by_provider

        return False
    except Exception as e:
        verbose_logger.debug(
            "Model not found or error in checking %s support. You passed model=%s, custom_llm_provider=%s. Error: %s",
            key,
            model,
            custom_llm_provider,
            e,
        )

        supported_by_provider = _supports_provider_info_factory(model, custom_llm_provider, key)
        if supported_by_provider is not None:
            return supported_by_provider

        return False


_supports_factory = supports_factory


def declared_value_factory(model: str, custom_llm_provider: str | None, key: str) -> str | None:
    """Return a string value the model map declares for *key*, or ``None`` when it says nothing.

    The string-valued sibling of :func:`_supports_factory` and
    :func:`is_explicitly_disabled_factory`, public like the latter because both are read
    from the provider configs rather than from this module, sharing their
    ``get_llm_provider`` -> ``_get_model_info_helper`` chain and their unprefixed-twin
    fallback (#20885), so a provider-prefixed entry that omits the key still answers
    from the bare entry that carries it.

    ``None`` means "the map does not say", never "the map says no" - callers decide what
    an unknown declaration implies, and for a capability gate that decision must be the
    conservative one.
    """
    try:
        resolved: Final = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
        resolved_model: Final = resolved[0]
        resolved_provider: Final = resolved[1]
        model_info: Final = get_model_info_helper(model=resolved_model, custom_llm_provider=resolved_provider)
        declared: Final = model_info.get(key)
        if isinstance(declared, str):
            return declared
        bare_model_key: Final = get_model_cost_key(resolved_model)
        bare_entry: Final = litellm.model_cost.get(bare_model_key) if bare_model_key is not None else None
        if isinstance(bare_entry, dict):
            bare_declared: Final = bare_entry.get(key)
            if isinstance(bare_declared, str):
                return bare_declared
        return None
    except Exception as e:  # noqa: BLE001  # an unreadable map entry means "not declared", never a failed call
        verbose_logger.debug(
            "Model not found or error in reading %s. You passed model=%s, custom_llm_provider=%s. Error: %s",
            key,
            model,
            custom_llm_provider,
            e,
        )
        return None


def is_explicitly_disabled_factory(model: str, custom_llm_provider: str | None, key: str) -> bool:
    """Return True only when the model map explicitly sets *key* to ``False``.

    This is the opt-out mirror of :func:`_supports_factory`.  Where
    ``_supports_factory`` requires an explicit ``True`` to return ``True``,
    this function requires an explicit ``False``.  A missing key (``None``)
    is treated as *not* disabled so that unknown or newly-added models are
    allowed through without any model-map entry.

    Uses the same ``get_llm_provider`` → ``_get_model_info_helper`` chain as
    ``_supports_factory`` so caching, fallback, and normalisation improvements
    apply here automatically.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider

    try:
        declared: Final = declared_authenticating_provider(model, custom_llm_provider)
        if declared is not None:
            model = model.removeprefix(f"{declared}/")
            custom_llm_provider = declared  # rebind-ok: same
        else:
            model, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model, custom_llm_provider=custom_llm_provider
            )
        model_info: Final = get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider)
        val: Final = model_info.get(key)
        if val is False:
            return True
        if val is None:
            bare_model_key: Final = get_model_cost_key(model)
            if bare_model_key is not None:
                bare_entry: Final = litellm.model_cost.get(bare_model_key) or {}
                if bare_entry.get(key) is False:
                    return True
        return False
    except Exception as e:
        verbose_logger.debug(
            "Model not found or error in checking %s disabled state. You passed model=%s, custom_llm_provider=%s. Error: %s",
            key,
            model,
            custom_llm_provider,
            e,
        )
        return False


def supports_audio_input(model: str, custom_llm_provider: str | None = None) -> bool:
    """Check if a given model supports audio input in a chat completion call"""
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_audio_input")


def supports_video_input(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_video_input")


def supports_box_questions(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_box_questions")


def supports_pdf_input(model: str, custom_llm_provider: str | None = None) -> bool:
    """Check if a given model supports pdf input in a chat completion call"""
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_pdf_input")


def supports_audio_output(model: str, custom_llm_provider: str | None = None) -> bool:
    """Check if a given model supports audio output in a chat completion call"""
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_audio_output")


def supports_prompt_caching(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports prompt caching and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (Optional[str]): The provider to be checked.

    Returns:
    bool: True if the model supports prompt caching, False otherwise.

    Raises:
    Exception: If the given model is not found or there's an error in retrieval.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_prompt_caching",
    )


def supports_prompt_cache_breakpoint(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_prompt_cache_breakpoint",
    )


def supports_assistant_prefill(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Whether the model can continue a prefilled assistant message (Anthropic's
    ``prefix: True`` trick and equivalents). Missing metadata reads as False,
    so a mid-stream fallback continuation is only routed to a model known to
    support it.
    """
    return _supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_assistant_prefill",
    )


def supports_thinking_cache_preservation(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_thinking_cache_preservation",
    )


def supports_computer_use(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports computer use and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (Optional[str]): The provider to be checked.

    Returns:
    bool: True if the model supports computer use, False otherwise.

    Raises:
    Exception: If the given model is not found or there's an error in retrieval.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_computer_use",
    )


def is_vision_explicitly_disabled(model: str, custom_llm_provider: str | None = None) -> bool:
    """True only when supports_vision is explicitly declared false for the model.

    The opt-out mirror of :func:`supports_vision`: a missing declaration reads as not
    disabled, so unknown or newly added models stay eligible for image routing.
    """
    return is_explicitly_disabled_factory(model, custom_llm_provider, "supports_vision")


def supports_vision(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports vision and return a boolean value.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (Optional[str]): The provider to be checked.

    Returns:
    bool: True if the model supports vision, False otherwise.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_vision",
    )


def supports_reasoning(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports reasoning and return a boolean value.
    """
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_reasoning")


def supports_anthropic_thinking_payload(model: str, custom_llm_provider: str | None = None) -> bool:
    return supports_factory(
        model=model, custom_llm_provider=custom_llm_provider, key="supports_anthropic_thinking_payload"
    )


def supports_none_reasoning_effort(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model accepts reasoning effort "none" and return a boolean value.
    """
    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key="supports_none_reasoning_effort")


def supports_mid_conversation_system(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model accepts a system role message after the leading system block and return a boolean value.
    """
    return supports_factory(
        model=model, custom_llm_provider=custom_llm_provider, key="supports_mid_conversation_system"
    )


class _DeploymentModelInfo(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    model_info: Mapping[str, object] | None = None
    base_model: object = None


def deployment_model_info(litellm_params: object) -> Mapping[str, object] | None:
    """The deployment's own ``model_info`` read off its litellm params."""
    return _DeploymentModelInfo.model_validate(litellm_params).model_info


def deployment_base_model(litellm_params: object) -> object:
    return _DeploymentModelInfo.model_validate(litellm_params).base_model


def deployment_declared_mid_conversation_system_support(model_info: object) -> bool | None:
    match model_info:
        case {"supports_mid_conversation_system": bool(declared)}:
            return declared
        case _:
            return None


def declares_system_first(model: str, custom_llm_provider: str | None, model_info: object) -> bool:
    deployment_declared: Final = deployment_declared_mid_conversation_system_support(model_info)
    if deployment_declared is not None:
        return not deployment_declared
    return is_explicitly_disabled_factory(model, custom_llm_provider, "supports_mid_conversation_system")


def declared_mid_conversation_system_support(
    model: str, custom_llm_provider: str | None, model_info: object
) -> bool | None:
    """
    The `supports_mid_conversation_system` the deployment's own model_info declares, else the one the
    cost map declares for the model, else None when neither sets it.
    """
    if declares_system_first(model, custom_llm_provider, model_info):
        return False
    if deployment_declared_mid_conversation_system_support(model_info) or supports_mid_conversation_system(
        model, custom_llm_provider
    ):
        return True
    return None


def supports_native_structured_output(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports native structured outputs and return a boolean value.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_native_structured_output",
    )


def get_supported_regions(model: str, custom_llm_provider: str | None = None) -> list[str] | None:
    """
    Get a list of supported regions for a given model and provider.

    Parameters:
    model (str): The model name to be checked.
    custom_llm_provider (Optional[str]): The provider to be checked.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        model, custom_llm_provider = resolve_model_and_provider_for_metadata(
            model=model, custom_llm_provider=custom_llm_provider
        )

        model_info: Final = get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider)

        # Get the key used in model_cost to look up supported_regions
        # since ModelInfoBase doesn't include this field
        model_key: Final = model_info.get("key")
        if model_key is None:
            return None

        model_cost_data: Final = litellm.model_cost.get(model_key, {})
        supported_regions: Final = model_cost_data.get("supported_regions", None)
        if supported_regions is None:
            return None

        #########################################################
        # Ensure only list supported regions are returned
        #########################################################
        if isinstance(supported_regions, list):
            return supported_regions
        else:
            return None
    except Exception as e:
        verbose_logger.debug(
            "Model not found or error in checking supported_regions support. You passed model=%s, custom_llm_provider=%s. Error: %s",
            model,
            custom_llm_provider,
            e,
        )
        return None


def supports_embedding_image_input(model: str, custom_llm_provider: str | None = None) -> bool:
    """
    Check if the given model supports embedding image input and return a boolean value.
    """
    return supports_factory(
        model=model,
        custom_llm_provider=custom_llm_provider,
        key="supports_embedding_image_input",
    )


####### HELPER FUNCTIONS ################
def update_dictionary(existing_dict: dict[str, object], new_dict: Mapping[str, object]) -> dict[str, object]:
    for k, v in new_dict.items():
        if v is not None:
            # Convert stringified numbers to appropriate numeric types
            if isinstance(v, str):
                existing_dict[k] = _convert_stringified_numbers(v)
            elif isinstance(v, dict):
                nested_dict = cast(dict[str, object], v)
                existing_nested_value = existing_dict.get(k)
                if isinstance(existing_nested_value, dict):
                    existing_nested_dict = cast(dict[str, object], existing_nested_value)
                    existing_dict[k] = {**existing_nested_dict, **nested_dict}
                else:
                    existing_dict[k] = dict(nested_dict)
            else:
                existing_dict[k] = v

    return existing_dict


_update_dictionary = update_dictionary


def _convert_stringified_numbers(value: object):
    """Convert stringified numbers (including scientific notation) to appropriate numeric types."""
    if isinstance(value, str):
        try:
            # Try to convert to float first to handle scientific notation like "3e-07"
            if "e" in value.lower() or "." in value:
                return float(value)
            # Try to convert to int for whole numbers like "8192"
            else:
                return int(value)
        except (ValueError, TypeError):
            # If conversion fails, return the original string
            return value
    return value


_DEPLOYMENT_LIMIT_FIELDS: Final = DEPLOYMENT_SCOPED_TOKEN_LIMIT_FIELDS | DEPLOYMENT_SCOPED_RATE_LIMIT_FIELDS


def numeric_limits(model_info: Mapping[str, object]) -> Mapping[str, object]:
    """``model_info`` with each token and rate limit read the way registration stores it: a numeric string
    becomes its number."""
    return {
        key: _convert_stringified_numbers(value) if key in _DEPLOYMENT_LIMIT_FIELDS else value
        for key, value in model_info.items()
    }


def own_token_limit(model_info: Mapping[str, object] | None, field: str) -> int | None:
    """A deployment's own ``field`` read as a positive whole number of tokens, else ``None``."""
    limit: Final = None if model_info is None else coerce_token_limit(numeric_limits(model_info).get(field))
    return limit if limit is not None and limit > 0 else None


def derived_max_tokens(model_info: Mapping[str, object]) -> object:
    """``max_tokens`` as ``get_model_info`` derives it: the output limit, else the input limit."""
    limits: Final = numeric_limits(model_info)
    return limits.get("max_output_tokens") or limits.get("max_input_tokens")


def catalog_backend_names(model: str, custom_llm_provider: str | None) -> tuple[str, ...]:
    """Every name the catalog may list a deployment's backend model under. The provider is the declared one, or
    the model name's known provider prefix: resolving it would reach provider auth."""
    backend_key: Final = model if custom_llm_provider is None else f"{custom_llm_provider}/{model}"
    model_prefix: Final = model.partition("/")[0]
    catalog_provider: Final = (
        custom_llm_provider
        if custom_llm_provider is not None
        else model_prefix
        if model_prefix in LlmProvidersSet
        else None
    )
    provider_names: Final = (
        (model,) if catalog_provider is None else potential_model_names_in_lookup_order(model, catalog_provider)
    )
    return (backend_key, backend_key.replace("responses/", ""), *provider_names)


def _get_max_tokens_fallback_names(model: str) -> tuple[str, ...]:
    """The name ``get_max_tokens`` reads after ``model`` itself, which it reaches only when ``litellm.model_cost``
    has no row for ``model`` that states an output limit field, and never for the Hugging Face hub."""
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    row: Final = as_str_mapping(published_model_cost().get(model))
    if row is not None and ("max_output_tokens" in row or row.get("litellm_provider") in ("coreweave", "wandb")):
        return ()
    try:
        resolved_model, resolved_provider = resolve_model_and_provider_for_metadata(model=model)
    except Exception:  # noqa: BLE001  # get_llm_provider raises a bare Exception for a model it cannot place
        return ()
    return () if resolved_provider == "huggingface" else (resolved_model,)


def own_token_limit_applies(model: str, custom_llm_provider: str | None, field: str) -> bool:
    """Whether a deployment's own ``field`` is the limit for its calls to ``model``: the catalog, without what
    routers register, sets no ``field`` under the names the catalog lookup tries for it, nor, for the output limit,
    under the name ``get_max_tokens`` falls back to."""
    catalog: Final = catalog_with_runtime_registrations()
    named_provider: Final = (
        None if custom_llm_provider is not None and model.startswith(f"{custom_llm_provider}/") else custom_llm_provider
    )
    names: Final = (
        *catalog_backend_names(model, named_provider),
        *(_get_max_tokens_fallback_names(model) if field == "max_output_tokens" else ()),
    )
    return not any((catalog.get(name) or {}).get(field) is not None for name in names)


def shows_own_output_limit_as_max_tokens(
    own_model_info: Mapping[str, object], model: object, custom_llm_provider: object
) -> bool:
    """Whether ``/model/info`` shows a deployment's own ``max_output_tokens`` as its ``max_tokens``: it sets no
    ``max_tokens`` of its own, and its own output limit is the one its calls are clamped to."""
    if (
        numeric_limits(own_model_info).get("max_tokens") is not None
        or own_token_limit(own_model_info, "max_output_tokens") is None
        or not isinstance(model, str)
    ):
        return False
    return own_token_limit_applies(
        model, custom_llm_provider if isinstance(custom_llm_provider, str) else None, "max_output_tokens"
    )


_TOKEN_COST_FIELDS: Final = ("input_cost_per_token", "output_cost_per_token")
_DERIVED_NATIVE_OUTPUT_FIELDS: Final = frozenset(
    {"supports_native_structured_output", "supports_bedrock_native_structured_output_by_default"}
)


def _builtin_cost_map() -> dict[str, Mapping[str, object]]:
    return cast(dict[str, Mapping[str, object]], litellm.model_cost)


def _without_synthesized_fields(
    model_info: Mapping[str, object], key: str, value: Mapping[str, object]
) -> Mapping[str, object]:
    """``_get_model_info_helper`` synthesizes ``input_cost_per_token`` / ``output_cost_per_token`` = 0 when the raw
    entry has neither (#30198). Persisting those zeros would turn a name-priced entry into a free one and make
    ``_is_cost_explicitly_configured`` disable budget enforcement on the next re-registration.

    It also derives the native structured output flags from the row's other flags. Persisting the derived values
    would rewrite the flags Bedrock batch reads from the row, so the row keeps the ones it was given."""
    builtin_cost_map: Final = _builtin_cost_map()
    raw_fields: Final = frozenset(builtin_cost_map.get(str(model_info["key"]), builtin_cost_map.get(key, {})))
    return MappingProxyType(
        {
            name: field_value
            for name, field_value in model_info.items()
            if name not in _DERIVED_NATIVE_OUTPUT_FIELDS
            and (name not in _TOKEN_COST_FIELDS or name in raw_fields or name in value)
        }
    )


_REASONING_RATE: Final = "output_cost_per_reasoning_token"
_SERVICE_REASONING_TIERS: Final = ("priority", "flex", "ultrafast", "balanced")
_DIRECTION_RATE_FIELDS: Final = MappingProxyType(
    {
        "input_cost_per_token": ("input_cost_per_token",),
        "output_cost_per_token": ("output_cost_per_token", _REASONING_RATE),
    }
)
_RATE_TABLE: Final = TypeAdapter(Mapping[str, object])
_RATE_TIERS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _is_overridden_rate(name: str, overridden_fields: tuple[str, ...]) -> bool:
    is_variant: Final = name.startswith(tuple(f"{rate_field}_" for rate_field in overridden_fields))
    return name in overridden_fields or (is_variant and "_cache_" not in name)


def _without_overridden_rates(rates: Mapping[str, object], overridden_fields: tuple[str, ...]) -> Mapping[str, object]:
    return MappingProxyType(
        {name: rate for name, rate in rates.items() if not _is_overridden_rate(name, overridden_fields)}
    )


def _scheduled_token_tier_overrides(
    tier: Mapping[str, object],
    flat_prices: Mapping[str, object],
    input_rates: Mapping[str, object],
) -> Mapping[str, object]:
    # Billing inherits the registered row's text output rather than falling back to image output
    # when the override replaced a tier's billable text rate.
    registered_output: Final = "output_cost_per_token" in flat_prices and RustPrices.is_unit_price(
        tier.get("output_cost_per_token")
    )
    return {**input_rates, **({"_use_registered_text_output": True} if registered_output else {})}


def _rate_table_with_flat_prices(
    name: str,
    table: object,
    overridden_fields: tuple[str, ...],
    flat_prices: Mapping[str, object],
    *,
    preserve_scheduled_precedence: bool,
    registered_prices: Mapping[str, object],
) -> object:
    try:
        if name == "tiered_pricing":
            tiers: Final = _RATE_TIERS.validate_python(table)
            input_price: Final = flat_prices.get("input_cost_per_token")
            # Once the ladder prices input, every prompt band must keep the registered input rate.
            input_rates: Final = (
                {"input_cost_per_token": input_price}
                if preserve_scheduled_precedence
                and input_price is not None
                and RustPrices.token_tiers_price_input(tiers)
                else {}
            )
            return [
                {
                    **_without_overridden_rates(tier, overridden_fields),
                    **(
                        _scheduled_token_tier_overrides(tier, flat_prices, input_rates)
                        if preserve_scheduled_precedence and "range" in tier
                        else flat_prices
                    ),
                }
                for tier in tiers
            ]
        if name == "off_peak_pricing":
            rates: Final = _RATE_TABLE.validate_python(table)
            kept: Final = _without_overridden_rates(rates, overridden_fields)
            if not preserve_scheduled_precedence:
                return dict(kept)
            # Only a billable window rate takes precedence over the underlying rate.
            registered_reasoning: Final = registered_prices.get(_REASONING_RATE)
            overrides: Final = (
                {
                    **flat_prices,
                    _REASONING_RATE: (
                        registered_reasoning
                        if RustPrices.is_unit_price(registered_reasoning)
                        else flat_prices["output_cost_per_token"]
                    ),
                }
                if "output_cost_per_token" in flat_prices
                else flat_prices
            )
            # Only exact customer reasoning rates take precedence over the masked window rate.
            service_reasoning: Final = (
                {
                    tier: rate
                    for tier in _SERVICE_REASONING_TIERS
                    if RustPrices.is_unit_price(rate := registered_prices.get(f"{_REASONING_RATE}_{tier}"))
                }
                if _REASONING_RATE in overrides and RustPrices.is_unit_price(rates.get(_REASONING_RATE))
                else {}
            )
            return {
                **kept,
                **{
                    rate_field: overrides[rate_field] if RustPrices.is_unit_price(original) else original
                    for rate_field, original in rates.items()
                    if rate_field in overrides
                },
                **({"_registered_reasoning_by_tier": service_reasoning} if service_reasoning else {}),
            }
    except ValidationError:
        return table
    return table


def without_overridden_price_variants(
    entry: Mapping[str, object],
    value: Mapping[str, object],
    *,
    preserve_scheduled_precedence: bool = False,
) -> Mapping[str, object]:
    """A caller's flat ``input_cost_per_token`` / ``output_cost_per_token`` is that direction's price above every
    token threshold, for every service tier and batch, in every ``tiered_pricing`` tier and off-peak window, so each
    inherited rate that would stand in for it there, the reasoning-token rate included for output, is dropped, and
    each tier carries the flat price instead. Scheduled token tiers inherit output prices from the registered row.
    Scheduled windows carry these registered prices only in place of billable rates the window already sets."""
    flat_prices: Final = MappingProxyType(
        {
            cost_field: price
            for cost_field in _TOKEN_COST_FIELDS
            if (price := value.get(cost_field)) is not None
            and (not preserve_scheduled_precedence or RustPrices.is_unit_price(price))
        }
    )
    overridden_fields: Final = tuple(
        itertools.chain.from_iterable(_DIRECTION_RATE_FIELDS[cost_field] for cost_field in flat_prices)
    )
    if not overridden_fields:
        return entry
    return MappingProxyType(
        {
            name: _rate_table_with_flat_prices(
                name,
                field_value,
                overridden_fields,
                flat_prices,
                preserve_scheduled_precedence=preserve_scheduled_precedence,
                registered_prices=value,
            )
            for name, field_value in entry.items()
            if not _is_overridden_rate(name, overridden_fields)
        }
    )


def pricing_with_overrides(
    model_info: Mapping[str, object], registration: Mapping[str, object]
) -> Mapping[str, object]:
    from litellm.types.utils import is_server_derived_pricing_key

    overrides: Final = {
        name: value for name, value in registration.items() if value is not None and is_server_derived_pricing_key(name)
    }
    return update_dictionary(dict(without_overridden_price_variants(model_info, overrides)), overrides)


@dataclass(frozen=True, slots=True)
class _BuiltinCostMatch:
    key: str
    entry: Mapping[str, object]
    names_the_row: bool


@dataclass(frozen=True, slots=True)
class ModelInfoLookupMiss:
    tripped: bool


@dataclass(frozen=True, slots=True)
class _FallbackRegistration:
    entry: Mapping[str, object]
    matched_builtin: bool


def _fallback_registration(
    key: str, provider: str, value: Mapping[str, object], *, key_has_a_row: bool = True
) -> _FallbackRegistration:
    """The key keeps its own entry, seeded from the capability rules an unregistered lookup resolves it to, with the
    matched built-in entry on top. The matched row's provider stays behind, since the key's own lookup can reject it
    (an ``azure_ai/`` key never resolves to an ``openai`` entry), and the key keeps the provider its caller gave."""
    match: Final = _resolve_builtin_model_cost_entry(key=key, provider=provider, key_has_a_row=key_has_a_row)
    generalized: Final[Mapping[str, object]] = match_capability_generalizations(key) or {}
    if match is None:
        return _FallbackRegistration(entry=generalized, matched_builtin=False)
    inherited: Final = match.entry if match.names_the_row else without_overridden_price_variants(match.entry, value)
    own_fields: Final = {name: field_value for name, field_value in inherited.items() if name != "litellm_provider"}
    return _FallbackRegistration(entry={**generalized, **own_fields}, matched_builtin=True)


def _resolve_builtin_model_cost_entry(
    key: str, provider: str, *, key_has_a_row: bool = True
) -> _BuiltinCostMatch | None:
    """Best-effort lookup of a built-in ``model_cost`` entry for a custom key
    whose shape ``get_model_info`` cannot resolve (repeated provider prefixes
    like ``bedrock/bedrock/bedrock/us.anthropic.claude-sonnet-4-6`` or region
    aliases), or whose lookup tripped.

    The key itself is tried first, then the key behind its provider prefixes
    and bedrock route, so a catalog row whose lookup tripped inherits from
    itself rather than from a region-stripped sibling priced at the base rate.
    ``names_the_row`` is set when the match is the row the key names, which
    ``get_model_info`` resolves it to, so the caller keeps that row's rates as
    an untripped registration does. Returns ``None`` when no candidate exists
    under a provider ``get_model_info`` would accept for ``provider``, or, when
    the value names none, for the provider prefix the key itself carries,
    which is what ``get_model_info`` derives when it reads the key back.
    """
    from litellm.llms.bedrock.common_utils import (
        get_bedrock_cross_region_inference_regions,
        strip_bedrock_routing_prefix,
    )

    segments: Final = key.split("/")
    match_provider: Final = provider or (segments[0] if len(segments) > 1 and segments[0] in LlmProvidersSet else "")
    provider_prefix_count: Final = next(
        (idx for idx, segment in enumerate(segments[:-1]) if segment not in LlmProvidersSet), len(segments) - 1
    )
    prefix_stripped: Final = tuple("/".join(segments[idx:]) for idx in range(1, provider_prefix_count + 1))
    prefix_free: Final = prefix_stripped[-1] if prefix_stripped else key
    base: Final = (
        strip_bedrock_routing_prefix(prefix_free) if match_provider in ("bedrock", "bedrock_converse") else prefix_free
    )
    region_prefixes: Final = (
        *(f"{region}." for region in get_bedrock_cross_region_inference_regions()),
        "ap-northeast-1.",
    )
    region_stripped: Final = tuple(
        base[len(region_prefix) :] for region_prefix in region_prefixes if base.startswith(region_prefix)
    )
    stripped: Final = _strip_model_name(model=base, custom_llm_provider=match_provider) if match_provider else base
    row_names: Final = (key, *prefix_stripped, base, stripped)
    named: Final = (key, *prefix_stripped, base, *region_stripped, stripped)
    candidates: Final = named if key_has_a_row else tuple(name for name in named if name != key)

    builtin_cost_map: Final = _builtin_cost_map()
    for candidate in candidates:
        entry = builtin_cost_map.get(candidate)
        if (
            entry is not None
            and entry.get("litellm_provider") is not None
            and _check_provider_match(dict(entry), match_provider)
        ):
            return _BuiltinCostMatch(key=candidate, entry=dict(entry), names_the_row=candidate in row_names)
    return None


def is_generalized_model_info(model_info: ModelInfoBase) -> bool:
    """Whether ``model_info`` came from a fallback-generalization capability rule.

    Detected as the resolved key missing ``litellm.model_cost`` while matching a
    capability rule. A rule-derived entry carries no pricing and only a conservative
    family-baseline context window, so callers holding a second candidate name should
    prefer an exact cost-map entry from that name over this one.
    """
    key: Final = cast("Mapping[str, object]", model_info).get("key")  # cast-ok: partial dicts may omit "key"
    if not isinstance(key, str):
        return False
    return key not in litellm.model_cost and match_capability_generalizations(key) is not None


_REGISTRATION_ATTEMPTS: Final = 3

_ModelInfoT = TypeVar("_ModelInfoT", bound=ModelInfoBase)


def _lookup_mapped_model_info(lookup: Callable[[], _ModelInfoT]) -> _ModelInfoT | ModelInfoLookupMiss:
    try:
        info: Final = lookup()
    except ModelNotMappedError:
        return ModelInfoLookupMiss(tripped=False)
    except Exception:
        return ModelInfoLookupMiss(tripped=True)
    return ModelInfoLookupMiss(tripped=False) if is_generalized_model_info(info) else info


def lookup_model_info_for_registration(model: str, custom_llm_provider: str | None) -> ModelInfo | ModelInfoLookupMiss:
    return _lookup_mapped_model_info(lambda: get_model_info(model=model, custom_llm_provider=custom_llm_provider))


def lookup_catalog_model_info(model: str, custom_llm_provider: str | None) -> ModelInfoBase | ModelInfoLookupMiss:
    return _lookup_mapped_model_info(
        lambda: get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider, catalog_only=True)
    )


def registered_row_model_info(key: str, custom_llm_provider: str | None) -> ModelInfoBase | ModelInfoLookupMiss:
    """The ``litellm.model_cost`` row stored under exactly ``key``, even where a lookup of that name under
    ``custom_llm_provider`` would land on another row, such as ``<custom_llm_provider>/<key>``."""
    return _lookup_mapped_model_info(
        lambda: get_model_info_helper(
            model=key, custom_llm_provider=custom_llm_provider, catalog_only=True, exact_key=True
        )
    )


def _get_builtin_model_info_for_registration(
    model: str, custom_llm_provider: str | None
) -> ModelInfoBase | ModelInfoLookupMiss:
    """Resolve ``model`` to its built-in cost-map entry for registration merging.

    Misses when the lookup cannot map the model or resolved it via a
    fallback-generalization capability rule, since a rule-derived entry carries no
    pricing. A lookup that raised anything else, such as a concurrent registration
    changing the map mid-walk, is retried, so a transient failure registers exactly
    where the untripped lookup would.
    """
    lookups: Final = (
        _lookup_mapped_model_info(
            lambda: get_model_info_helper(
                model=model, custom_llm_provider=custom_llm_provider, catalog_only=True, own_names_only=True
            )
        )
        for _ in range(_REGISTRATION_ATTEMPTS)
    )
    return next(
        (lookup for lookup in lookups if not (isinstance(lookup, ModelInfoLookupMiss) and lookup.tripped)),
        ModelInfoLookupMiss(tripped=True),
    )


def _skips_builtin_registration_lookup(key: str, provider: object) -> bool:
    return provider in PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO or any(
        key.startswith(f"{p}/") for p in PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO
    )


def model_cost_registration_row(key: str, provider: object) -> Mapping[str, object]:
    """The row a ``register_model`` write of a ``key`` entry with this ``litellm_provider`` merges onto: the
    ``litellm.model_cost`` row it resolves to (``openai/o3-pro`` lands on ``o3-pro``), else the row it seeds ``key``
    with from the built-in entry it falls back to (an OpenAI fine-tune takes its base model's row)."""
    base: Final = registration_base(key, {"litellm_provider": provider}, custom_llm_provider=None)
    return _builtin_cost_map().get(base.key) or base.base


def model_cost_registration_key(key: str) -> str:
    """The ``litellm.model_cost`` row a ``register_model`` write of ``key`` lands on (``typesafe/typesafe/jev-1.13.0``
    lands on ``typesafe/jev-1.13.0``)."""
    return registration_base(key, {}, custom_llm_provider=None).key


def _is_prefixed_bedrock_arn_of(key: str, landed_key: str) -> bool:
    return landed_key.startswith("arn:") and key != landed_key


def _is_plain_row_of_routed_name(key: str, landing_key: str, custom_llm_provider: str | None) -> bool:
    return landing_key != key and _strip_api_routing_prefix(key, custom_llm_provider) != key


def registration_base(key: str, value: Mapping[str, object], custom_llm_provider: str | None) -> Landing:
    provider: Final = str(value.get("litellm_provider") or "")
    if _skips_builtin_registration_lookup(key, provider):
        return Landing(key=key, base=dict(_builtin_cost_map().get(key, {})), matched_builtin=True)
    builtin_model_info: Final = _get_builtin_model_info_for_registration(
        model=key, custom_llm_provider=custom_llm_provider
    )
    if not isinstance(builtin_model_info, ModelInfoLookupMiss) and not _is_prefixed_bedrock_arn_of(
        key, builtin_model_info["key"]
    ):
        return Landing(
            key=(
                key
                if _is_plain_row_of_routed_name(key, builtin_model_info["key"], custom_llm_provider)
                else builtin_model_info["key"]
            ),
            base=dict(_without_synthesized_fields(builtin_model_info, key=key, value=value)),
            matched_builtin=True,
        )
    fallback: Final = _fallback_registration(key=key, provider=provider, value=value)
    return Landing(key=key, base=dict(fallback.entry), matched_builtin=fallback.matched_builtin)


def deployment_row_registered_alone(key: str, value: Mapping[str, object]) -> AliasedCostEntry:
    """The row a ``register_model`` entry writes when no row answers to ``key`` yet. ``registration_base`` starts a
    key that already has a row of its own from that row."""
    provider: Final = str(value.get("litellm_provider") or "")
    if _skips_builtin_registration_lookup(key, provider):
        return model_cost_registration_write(None, {}, value)
    base: Final = _fallback_registration(key=key, provider=provider, value=value, key_has_a_row=False).entry
    return model_cost_registration_write(None, base, value)


_CACHE_PRICE_KEYS: Final = ("cache_read_input_token_cost", "cache_creation_input_token_cost")


def _prices_tokens_without_cache_read_price(value: Mapping[str, object]) -> bool:
    return (
        value.get("cache_read_input_token_cost") is None
        and value.get("tiered_pricing") is None
        and (value.get("input_cost_per_token") is not None or value.get("output_cost_per_token") is not None)
    )


def _unset_cache_prices(value: Mapping[str, object]) -> str:
    return " and ".join(key for key in _CACHE_PRICE_KEYS if value.get(key) is None)


def _warn_unpriced_cache(unmatched: Mapping[str, Mapping[str, object]], warning_display_name: str | None) -> None:
    for key, registration in unmatched.items():
        if _prices_tokens_without_cache_read_price(registration):
            verbose_logger.warning(
                "register_model: model=%s has custom pricing but not in built-in cost map and no prefix/region variant matched; cache tokens without a price of their own fall back to LiteLLM's default rate, usually this model's input price (0 when it has none), and a higher rate for a 1-hour cache write unless cache writes are priced at 0. To price them separately, add %s to model_info",
                warning_display_name or key,
                _unset_cache_prices(registration),
            )


def bedrock_native_output_default(model_info: Mapping[str, object]) -> bool | None:
    legacy: Final = model_info.get("supports_bedrock_native_structured_output_by_default")
    if isinstance(legacy, bool):
        return legacy
    current: Final = model_info.get("bedrock_supports_native_structured_output_by_default_v2")
    return current if isinstance(current, bool) else None


def bedrock_native_output_flag(model_info: Mapping[str, object]) -> bool | None:
    opted_in: Final = model_info.get("supports_bedrock_native_structured_output")
    by_default: Final = bedrock_native_output_default(model_info)
    if isinstance(by_default, bool):
        return by_default and opted_in is not False
    if opted_in is True or model_info.get("supports_native_structured_output") is True:
        return True
    return False if opted_in is False else None


def native_structured_output_support(model_info: Mapping[str, object]) -> bool | None:
    flag: Final = bedrock_native_output_flag(model_info)
    if isinstance(flag, bool):
        return flag
    declared: Final = model_info.get("supports_native_structured_output")
    return declared if isinstance(declared, bool) else None


def _sets_video_price_per_second(value: Mapping[str, object]) -> bool:
    return any(value.get(name) is not None for name in ("output_cost_per_second", "output_cost_per_video_per_second"))


def _has_search_tiers(value: Mapping[str, object]) -> bool:
    tiers: Final = as_object_list(value.get("tiered_pricing"))
    first_tier: Final = as_str_mapping(tiers[0]) if tiers else None
    return first_tier is not None and "max_results_range" in first_tier


def base_fields_replaced_by(
    value: Mapping[str, object], previous: Mapping[str, object] | None = None
) -> frozenset[str]:
    """Base-row fields a registration supersedes without naming them."""
    explicit_cache_read: Final[frozenset[str]] = (
        frozenset({"explicit_cache_read_input_token_cost"})
        if value.get("cache_read_input_token_cost") is not None
        and value.get("explicit_cache_read_input_token_cost") is None
        else frozenset()
    )
    flat_video_price: Final[frozenset[str]] = (
        frozenset({"output_cost_per_video"})
        if value.get("output_cost_per_video") is None and _sets_video_price_per_second(value)
        else frozenset()
    )
    search_tiers: Final[frozenset[str]] = (
        frozenset({"input_cost_per_query"})
        if value.get("input_cost_per_query") is None and _has_search_tiers(value)
        else frozenset()
    )
    search_price: Final[frozenset[str]] = (
        frozenset({"tiered_pricing"})
        if value.get("input_cost_per_query") is not None
        and value.get("tiered_pricing") is None
        and previous is not None
        and _has_search_tiers(previous)
        else frozenset()
    )
    return explicit_cache_read | flat_video_price | search_price | search_tiers


def model_cost_registration_write(
    current: Mapping[str, object] | None, base: Mapping[str, object], registration: Mapping[str, object]
) -> AliasedCostEntry:
    """The row a ``register_model`` entry writes over ``current``."""
    # ``get_model_info`` returns ``litellm_provider: None`` when the
    # provider is unknown (e.g. custom deployments registered via
    # ``Router.add_deployment``). Persisting that None into
    # ``litellm.model_cost`` causes ``_check_provider_match`` to drop
    # custom pricing on subsequent cost lookups.
    existing_model: Final = {
        name: field_value for name, field_value in base.items() if name != "litellm_provider" or field_value is not None
    }
    replaced: Final = base_fields_replaced_by(registration, current or base)
    entry: Final = {
        **update_dictionary(existing_model, registration),
        **dict.fromkeys(replaced),
    }
    names: Final = current.names if isinstance(current, AliasedCostEntry) else ()
    previous_fields: Final[frozenset[str]] = (
        current.registered_fields if isinstance(current, AliasedCostEntry) else frozenset()
    )
    supplied: Final = frozenset(name for name, value in registration.items() if value is not None)
    registered_fields: Final = (previous_fields - (replaced & {"tiered_pricing", "input_cost_per_query"})) | supplied
    return AliasedCostEntry({**(current or {}), **entry}, names, registered_fields)


@dataclass(slots=True)
class _RegistrationBatch:
    name_index_is_current: bool

    def keeps_the_name_index_current_for(self, entries: Mapping[str, Mapping[str, object]]) -> bool:
        if entries and not self.name_index_is_current:
            model_cost_inputs.invalidate()
            self.name_index_is_current = True
        return self.name_index_is_current


_registration_batch: Final[ContextVar[_RegistrationBatch | None]] = ContextVar("_registration_batch", default=None)


@contextmanager
def model_cost_registration_batch() -> Generator[None]:
    """Register many entries as one batch, as a router registering its deployments does.

    A registration drops the name index over ``litellm.model_cost`` so it heals a key changed by hand
    in a way the dict's stamp missed, and the next lookup rebuilds it by scanning every key. Only the
    first registration of a batch that has entries drops it and each later one keeps it current as it writes, so
    registering N deployments scans the table once instead of N times, and a batch that registers
    nothing scans nothing. A key changed by hand after that first registration, in a way the stamp
    cannot see, is found by the first registration after the batch."""
    if _registration_batch.get() is not None:
        yield
        return
    batching: Final = _registration_batch.set(_RegistrationBatch(name_index_is_current=False))
    try:
        yield
    finally:
        _registration_batch.reset(batching)


def _trusts_the_name_index(entries: Mapping[str, Mapping[str, object]]) -> bool:
    batch: Final = _registration_batch.get()
    return batch is not None and batch.keeps_the_name_index_current_for(entries)


def _published_row_registered_over(published_rows: Mapping[str, object], key: str) -> Mapping[str, object] | None:
    """The cost map row a registration under ``key`` merges onto: the row of that name, or for a ``provider/model``
    key with no row of its own, the ``model`` row of that provider"""
    exact: Final = as_str_mapping(published_rows.get(key))
    if exact is not None or "/" not in key:
        return exact
    provider, name = key.split("/", 1)
    row: Final = as_str_mapping(published_rows.get(name))
    return row if row is not None and row.get("litellm_provider") == provider else None


def _register_on_current_map(
    entries: Mapping[str, Mapping[str, object]], persist: bool, custom_llm_provider: str | None
) -> Mapping[str, Mapping[str, object]]:
    """Writes ``entries`` into the live table and returns those no built-in row matched."""
    for _ in range(_REGISTRATION_ATTEMPTS - 1):
        live = litellm.model_cost
        written = model_cost_inputs.register(
            live, entries, persist, custom_llm_provider, _trusts_the_name_index(entries)
        )
        if isinstance(written, RustRegistered) and litellm.model_cost is live:
            return written.unmatched
    last: Final = model_cost_inputs.register(
        None, entries, persist, custom_llm_provider, _trusts_the_name_index(entries)
    )
    return last.unmatched if isinstance(last, RustRegistered) else {}


@dataclass(frozen=True, slots=True)
class _RegisteredCatalog(Mapping[str, Mapping[str, object]]):
    inputs: ModelCostMap

    def __getitem__(self, key: str) -> Mapping[str, object]:
        row: Final = self.inputs.registered_row(key)
        if row is None:
            raise KeyError(key)
        return MappingProxyType(row)

    def __iter__(self) -> Iterator[str]:
        return iter(self.inputs.registered_keys())

    def __len__(self) -> int:
        return len(self.inputs.registered_keys())


def catalog_with_runtime_registrations() -> Mapping[str, Mapping[str, object]]:
    """The loaded catalog plus ``register_model`` calls, without what routers register for their deployments."""
    return _RegisteredCatalog(model_cost_inputs)


def runtime_model_cost_registrations(
    model: str, custom_llm_provider: str
) -> tuple[tuple[str, Mapping[str, object]], ...]:
    names: Final = get_potential_model_names(model, custom_llm_provider)
    candidates: Final = (
        model,
        names["combined_model_name"],
        f"{custom_llm_provider}/{names['split_model']}",
        names["split_model"],
        names["stripped_model_name"],
    )
    entries: Final = ((key, _builtin_cost_map().get(key)) for key in dict.fromkeys(candidates))
    registered: Final = (
        (key, entry) for key, entry in entries if isinstance(entry, AliasedCostEntry) and entry.registered_fields
    )
    return tuple(
        (key, MappingProxyType({name: value for name, value in entry.items() if name in entry.registered_fields}))
        for key, entry in registered
    )


def provider_matched_runtime_model_cost_registrations(
    model: str, custom_llm_provider: str
) -> tuple[tuple[str, Mapping[str, object]], ...]:
    """Include direct registrations and their resolved catalog rows, retaining the effective provider constraint."""
    names: Final = get_potential_model_names(model, custom_llm_provider)
    candidates: Final = (
        model,
        names["combined_model_name"],
        f"{custom_llm_provider}/{names['split_model']}",
        names["split_model"],
        names["stripped_model_name"],
    )
    published_rows: Final = (
        _resolve_builtin_model_cost_entry(key=candidate, provider=custom_llm_provider) for candidate in candidates
    )
    landings: Final = tuple(match.key for match in published_rows if match is not None)
    table: Final = _builtin_cost_map()
    entries: Final = ((key, table.get(key)) for key in dict.fromkeys((*candidates, *landings)))
    return tuple(
        (key, MappingProxyType({name: value for name, value in entry.items() if name in entry.registered_fields}))
        for key, entry in entries
        if isinstance(entry, AliasedCostEntry)
        and entry.registered_fields
        and _check_provider_match(dict(entry), custom_llm_provider)
    )


class _LiveDeploymentReplay:
    """Single-slot holder for the callback that rebuilds live router deployments.

    A class attribute rather than a module global so there is one writer and one
    reader, and neither needs a ``global`` statement.
    """

    callback: Callable[[], None] | None = None
    # Replays other router cores add beside the slot, run after it.
    extra: tuple[Callable[[], None], ...] = ()


def add_live_deployment_replay(replay: Callable[[], None]) -> None:
    """Add a callback that re-asserts another router core's live deployments after a refresh."""
    _LiveDeploymentReplay.extra = (*_LiveDeploymentReplay.extra, replay)


def reapply_runtime_model_cost_registrations() -> None:
    """Re-apply runtime model metadata on top of a freshly adopted cost map.

    Adopting a new catalog replaces ``litellm.model_cost`` wholesale, which on
    its own discards everything registered at runtime: the deployment
    ``model_info`` the Router registers from ``model_list``, and pricing
    overrides passed to ``register_model``. Both are re-applied here so a price
    data reload only updates pricing rather than erasing operator-supplied model
    metadata.

    The two are restored differently, and the difference is what keeps this
    bounded. Deployment metadata is re-derived from the routers that are alive
    right now, so a deployment that has been deleted or repointed, and a router
    that has been discarded, are simply not part of the rebuild; nothing has to
    withdraw them and nothing accumulates. Only ``register_model`` calls that
    have no such owner are recorded and replayed, and a registration describing
    a single request opts out of even that.
    """
    replaying: Final = _registration_batch.set(_RegistrationBatch(name_index_is_current=True))
    try:
        if _LiveDeploymentReplay.callback is not None:
            _LiveDeploymentReplay.callback()
        for extra_replay in _LiveDeploymentReplay.extra:
            extra_replay()
    finally:
        _registration_batch.reset(replaying)
    reapplied: Final = model_cost_inputs.reapply(litellm.model_cost)
    if isinstance(reapplied, RustRegistered):
        _warn_unpriced_cache(reapplied.unmatched, None)


def cost_map_omits_token_price(*keys: object) -> bool:
    """Whether the raw ``litellm.model_cost`` entries under ``keys`` exist but none carries a per-token price.

    ``get_model_info`` substitutes 0 for a missing price, which reads exactly like a declared
    zero. Surfaces that report pricing use this to keep an unpriced deployment at ``None``.
    """
    entries: Final = tuple(
        entry
        for entry in (litellm.model_cost.get(key) for key in keys if isinstance(key, str))
        if isinstance(entry, dict)
    )
    return len(entries) > 0 and not any(
        "input_cost_per_token" in entry or "output_cost_per_token" in entry for entry in entries
    )


def register_model(
    model_cost: str | dict | None,
    *,
    persist_across_reloads: bool = True,
    warning_display_name: str | None = None,
    custom_llm_provider: str | None = None,
    add_to_provider_model_sets: bool = True,
):
    """
    Register new / Override existing models (and their pricing) to specific providers.
    Provide EITHER a model cost dictionary or a url to a hosted json blob
    Example usage:
    model_cost_dict = {
        "gpt-4": {
            "max_tokens": 8192,
            "input_cost_per_token": 0.00003,
            "output_cost_per_token": 0.00006,
            "litellm_provider": "openai",
            "mode": "chat"
        },
    }

    ``persist_across_reloads`` controls whether the registration is replayed
    when the cost map is refreshed. It defaults to True because a caller
    registering a model is declaring durable intent. Pass False for a
    registration that only describes one request, so it is dropped rather than
    re-asserted over every future catalog.

    ``warning_display_name`` names the model in the missing-cache-pricing
    warning instead of the registered key, for callers that register under an
    opaque key (e.g. the router's hashed deployment ids).

    ``custom_llm_provider`` scopes the built-in cost-map match to entries for
    that provider, so a deployment id that happens to equal another provider's
    catalog key stays its own provider-less entry instead of merging into it.

    ``add_to_provider_model_sets`` adds the keys to the per-provider model sets
    behind provider resolution and wildcard model listing. Pass False when the
    keys are opaque ids rather than model names (e.g. router deployment ids).
    """

    from litellm.cost.shared.batch_rates import with_own_batch_rates

    if model_cost is None:
        return None
    loaded_model_cost: Final = (
        model_cost if isinstance(model_cost, dict) else (fetch_registration_document(model_cost) or {})
    )
    published_rows: Final = published_model_cost()
    written: Final = {
        str(key): dict(_RATE_TABLE.validate_python(value) if persist_across_reloads else value)
        for key, value in loaded_model_cost.items()
    }
    entries: Final = {
        key: dict(with_own_batch_rates(entry, _published_row_registered_over(published_rows, key)))
        for key, entry in written.items()
    }
    unmatched: Final = _register_on_current_map(entries, persist_across_reloads, custom_llm_provider)
    _warn_unpriced_cache(unmatched, warning_display_name)
    if add_to_provider_model_sets:
        openrouter_names: Final = frozenset(
            key.split("/", 1)[-1] for key, value in entries.items() if value.get("litellm_provider") == "openrouter"
        )
        adds_openrouter_names: Final = not openrouter_names <= litellm.openrouter_models
        litellm.openrouter_models.update(openrouter_names)
        litellm.add_registered_models(loaded_model_cost, refresh_lists=adds_openrouter_names)
    return model_cost


_MAX_DROPPED_PARAM_WARNINGS: Final = 1000
_warned_dropped_params: Final[set[tuple[object, ...]]] = set()  # mutable-ok: capped dedup set
_warned_dropped_params_lock: Final = threading.Lock()


def _warn_dropped_params(param_names: Iterable[str], model: str | None, custom_llm_provider: str | None) -> None:
    names: Final = tuple(sorted(param_names))
    key: Final = (names, model, custom_llm_provider)
    with _warned_dropped_params_lock:
        if not names or key in _warned_dropped_params or len(_warned_dropped_params) >= _MAX_DROPPED_PARAM_WARNINGS:
            return
        _warned_dropped_params.add(key)
        is_last_warning: Final = len(_warned_dropped_params) == _MAX_DROPPED_PARAM_WARNINGS
    verbose_logger.warning(
        "Dropping unsupported params %s for model=%s (drop_params=True) because %s does not support them. "
        "This is logged once per model and set of params.",
        list(names),
        model,
        custom_llm_provider,
    )
    if is_last_warning:
        verbose_logger.warning(
            "Logged %d distinct dropped-param warnings, further ones are suppressed for this process.",
            _MAX_DROPPED_PARAM_WARNINGS,
        )


def _should_drop_param(k: object, additional_drop_params: object) -> bool:
    if isinstance(additional_drop_params, (list, tuple)) and k in additional_drop_params:
        return True  # allow user to drop specific params for a model - e.g. vllm - logit bias

    return False


def _bedrock_route_for_request(
    model: str,
    passed_params: Mapping[str, object],
    additional_drop_params: Sequence[str] | None,
    model_info: Mapping[str, object] | None,
) -> BedrockRoute:
    from litellm.llms.bedrock.common_utils import bedrock_route_for_request

    return bedrock_route_for_request(model, passed_params, additional_drop_params, model_info)


def _get_non_default_params(
    passed_params: Mapping[str, object], default_params: Mapping[str, object], additional_drop_params: object
) -> dict[str, object]:
    non_default_params: Final[dict[str, object]] = {}
    for k, v in passed_params.items():
        if (
            k in default_params
            and v != default_params[k]
            and _should_drop_param(k=k, additional_drop_params=additional_drop_params) is False
        ):
            non_default_params[k] = v

    return non_default_params


_OPENAI_SDK_ONLY_TRANSCRIPTION_PARAMS: Final = frozenset(("languages", "keywords", "stream"))


def get_optional_params_transcription(
    model: str,
    custom_llm_provider: str,
    language: str | None = None,
    languages: Sequence[str] | None = None,
    keywords: Sequence[str] | None = None,
    prompt: str | None = None,
    response_format: str | None = None,
    temperature: int | None = None,
    timestamp_granularities: list[Literal["word", "segment"]] | None = None,
    stream: bool | None = None,
    drop_params: bool | None = None,
    *,
    best_effort: object = None,
    **kwargs,
):
    from litellm.constants import OPENAI_TRANSCRIPTION_PARAMS

    # retrieve all parameters passed to the function
    passed_params: Final = locals().copy()

    passed_params.pop("OPENAI_TRANSCRIPTION_PARAMS")
    passed_params.pop("model")
    passed_params.pop("custom_llm_provider")
    passed_params.pop("drop_params")
    passed_params.pop("best_effort")
    normalized_drop_params: Final = normalize_drop_params(drop_params, best_effort=best_effort)
    special_params: Final = as_str_mapping(_OPAQUE_VALUE.validate_python(passed_params.pop("kwargs"))) or {}
    from litellm.litellm_core_utils.audio_utils.transcription_streaming import (
        transcription_stream_flag,
        transcription_stream_unset,
    )

    passed_params.update(
        {k: v for k, v in special_params.items() if not is_kept_out_of_request_body(k, custom_llm_provider)}
    )

    sends_through_openai_sdk: Final = custom_llm_provider in ("openai", "azure")
    drops_unsupported_params: Final = normalized_drop_params is True or litellm.drop_params is True
    provider_config: Final = (
        ProviderConfigManager.get_provider_audio_transcription_config(
            model=model,
            provider=LlmProviders(custom_llm_provider),
        )
        if custom_llm_provider is not None
        else None
    )
    provider_keywords: Final = (
        ("keywords",)
        if provider_config is not None and "keywords" in provider_config.get_supported_openai_params(model=model)
        else ()
    )
    transcription_params: Final = (
        OPENAI_TRANSCRIPTION_PARAMS
        if sends_through_openai_sdk or drops_unsupported_params or custom_llm_provider == "gnani"
        else [
            param
            for param in OPENAI_TRANSCRIPTION_PARAMS
            if param not in _OPENAI_SDK_ONLY_TRANSCRIPTION_PARAMS or param in provider_keywords
        ]
    )
    extra_openai_params: Final = GNANI_REJECTED_OPENAI_TRANSCRIPTION_PARAMS if custom_llm_provider == "gnani" else ()
    default_params: Final = {
        param: None for param in (*transcription_params, "prompt", "temperature", *extra_openai_params)
    }
    stream_unset: Final = transcription_stream_unset(stream)
    malformed_stream: Final = not stream_unset and transcription_stream_flag(stream) is None
    if malformed_stream and not drops_unsupported_params:
        raise UnsupportedParamsError(
            status_code=400,
            message="`stream` must be a boolean. To drop it from the call, set `litellm.drop_params = True`.",
        )

    gnani_stream_off: Final = custom_llm_provider == "gnani" and transcription_stream_flag(stream) is False
    stream_ignored: Final = stream_unset or malformed_stream or gnani_stream_off
    passed_entries: Final[Mapping[str, object]] = MappingProxyType(passed_params)
    non_default_params: Final = {
        k: v
        for k, v in passed_entries.items()
        if k in default_params and v != default_params[k] and not (k == "stream" and stream_ignored)
    }
    optional_params: dict[str, object] = {}

    ## raise exception if non-default value passed for non-openai/azure embedding calls
    def _check_valid_arg(supported_params: Collection[str]):
        if len(non_default_params.keys()) > 0:
            keys: Final = list(non_default_params.keys())
            for k in keys:
                if drops_unsupported_params and k not in supported_params:
                    non_default_params.pop(k, None)
                elif k not in supported_params:
                    raise UnsupportedParamsError(
                        status_code=500,
                        message=f"Setting `{k}` is not supported by {custom_llm_provider}. To drop it from the call, set `litellm.drop_params = True`.",
                    )
            return non_default_params

    if custom_llm_provider == "openai" or custom_llm_provider == "azure":
        optional_params = non_default_params
    elif custom_llm_provider == "groq":
        supported_params = litellm.GroqSTTConfig().get_supported_openai_params_stt()
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.GroqSTTConfig().map_openai_params_stt(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=normalized_drop_params if normalized_drop_params is not None else False,
        )
    elif custom_llm_provider == "bedrock":
        from litellm.llms.bedrock.audio_transcription import (
            UnsupportedTranscriptionParams,
            map_openai_transcription_params,
        )

        match map_openai_transcription_params(
            non_default_params, drop_params=normalized_drop_params is True or litellm.drop_params is True
        ):
            case UnsupportedTranscriptionParams(message=message):
                raise UnsupportedParamsError(message=message, llm_provider="bedrock")
            case mapped_params:
                optional_params = dict(mapped_params)
    elif provider_config is not None:  # custom audio transcription config
        supported_params = provider_config.get_supported_openai_params(model=model)
        _check_valid_arg(supported_params=supported_params)
        optional_params = provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drops_unsupported_params,
        )

    optional_params = add_provider_specific_params_to_optional_params(
        optional_params=optional_params,
        passed_params=passed_params,
        custom_llm_provider=custom_llm_provider,
        openai_params=list(default_params) if custom_llm_provider == "bedrock" else transcription_params,
        use_json_provider_transport=provider_config is None or not provider_config.has_native_transcription_endpoint,
        additional_drop_params=kwargs.get("additional_drop_params", None),
    )
    extra_body: Final = optional_params.get("extra_body")
    if isinstance(extra_body, dict) and not extra_body:
        optional_params.pop("extra_body")

    return optional_params


def _map_openai_size_to_vertex_ai_aspect_ratio(size: str | None) -> str:
    """Map OpenAI size parameter to Vertex AI aspectRatio."""
    if size is None:
        return "1:1"

    # Map OpenAI size strings to Vertex AI aspect ratio strings
    # Vertex AI accepts: "1:1", "9:16", "16:9", "4:3", "3:4"
    size_to_aspect_ratio: Final = {
        "256x256": "1:1",  # Square
        "512x512": "1:1",  # Square
        "1024x1024": "1:1",  # Square (default)
        "1792x1024": "16:9",  # Landscape
        "1024x1792": "9:16",  # Portrait
    }
    return size_to_aspect_ratio.get(size, "1:1")  # Default to square if size not recognized


_EXTRA_BODY_FIELDS: Final = TypeAdapter(dict[str, object])


def _without_dropped_extra_body_params(
    optional_params: Mapping[str, object], additional_drop_params: Sequence[str] | None
) -> Mapping[str, object]:
    extra_body: Final = optional_params.get("extra_body")
    if not additional_drop_params or not isinstance(extra_body, dict):
        return optional_params
    return {
        **optional_params,
        "extra_body": {
            key: value
            for key, value in _EXTRA_BODY_FIELDS.validate_python(extra_body).items()
            if key not in additional_drop_params
        },
    }


def _takes_openai_image_params_unmapped(custom_llm_provider: str | None) -> bool:
    if custom_llm_provider in ("openai", "azure") or custom_llm_provider in litellm.openai_compatible_providers:
        return True
    return custom_llm_provider not in ("bedrock", "vertex_ai") and any(
        item["provider"] == custom_llm_provider for item in litellm.custom_provider_map
    )


def get_optional_params_image_gen(
    model: str | None = None,
    n: int | None = None,
    quality: str | None = None,
    response_format: str | None = None,
    size: str | None = None,
    style: str | None = None,
    user: str | None = None,
    imageConfig: Mapping[str, object] | None = None,
    custom_llm_provider: str | None = None,
    additional_drop_params: Sequence[str] | None = None,
    provider_config: BaseImageGenerationConfig | None = None,
    drop_params: bool | None = None,
    *,
    best_effort: object = None,
    **kwargs: object,
) -> dict[str, object]:
    # retrieve all parameters passed to the function
    passed_params: Final = locals()
    passed_params.pop("model", None)
    passed_params.pop("custom_llm_provider")
    passed_params.pop("provider_config", None)
    passed_params.pop("drop_params", None)
    passed_params.pop("best_effort")
    normalized_drop_params: Final = normalize_drop_params(drop_params, best_effort=best_effort)
    passed_params.pop("additional_drop_params", None)
    passed_params.pop("kwargs")
    special_params: Final[Mapping[str, object]] = kwargs
    for k, v in special_params.items():
        if (
            k.startswith("aws_")
            and (custom_llm_provider != "bedrock" and custom_llm_provider != "sagemaker")
            or k == "hf_model_name"
            and custom_llm_provider != "sagemaker"
        ):  # allow dynamically setting boto3 init logic
            continue
        elif (
            k.startswith("vertex_") and custom_llm_provider != "vertex_ai" and custom_llm_provider != "vertex_ai_beta"
        ):  # allow dynamically setting vertex ai init logic
            continue
        passed_params[k] = v

    provider_supported_params: Final[tuple[str, ...]] = (
        tuple(provider_config.get_supported_openai_params(model=model or "")) if provider_config is not None else ()
    )
    default_params: Final = {
        "n": None,
        "quality": None,
        "response_format": None,
        "size": None,
        "style": None,
        "user": None,
        "imageConfig": None,
        "tools": None,
        "web_search_options": None,
        **{k: None for k in provider_supported_params},
    }

    non_default_params: Final = _get_non_default_params(
        passed_params=passed_params,
        default_params=default_params,
        additional_drop_params=additional_drop_params,
    )
    optional_params: dict[str, object] = {}

    ## raise exception if non-default value passed for non-openai/azure embedding calls
    def _check_valid_arg(supported_params: Collection[str], satisfied_params: Collection[str] = ()):
        can_drop: Final = litellm.drop_params is True or normalized_drop_params is True
        if len(non_default_params.keys()) > 0:
            keys: Final = list(non_default_params.keys())
            _warn_dropped_params(
                (k for k in keys if can_drop and k not in supported_params and k not in satisfied_params),
                model,
                custom_llm_provider,
            )
            for k in keys:
                if k in satisfied_params or (can_drop and k not in supported_params):
                    non_default_params.pop(k, None)
                    passed_params.pop(k, None)
                elif k not in supported_params:
                    raise UnsupportedParamsError(
                        status_code=500,
                        message=f"Setting `{k}` is not supported by {custom_llm_provider}, {model}. To drop it from the call, set `litellm.drop_params = True`.",
                    )
            return non_default_params

    if provider_config is not None:
        supported_params = provider_config.get_supported_openai_params(model=model or "")
        _check_valid_arg(
            supported_params=supported_params,
            satisfied_params=(
                ("response_format",)
                if response_format == provider_config.get_native_response_format(model or "")
                else ()
            ),
        )
        optional_params = provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model or "",
            drop_params=litellm.drop_params is True or normalized_drop_params is True,
        )
    elif _takes_openai_image_params_unmapped(custom_llm_provider):
        optional_params = non_default_params
    elif custom_llm_provider == "bedrock":
        config_class: Final = litellm.BedrockImageGeneration.get_config_class(model=model)
        supported_params = config_class.get_supported_openai_params(model=model)
        _check_valid_arg(
            supported_params=supported_params,
            satisfied_params=("response_format",) if response_format == "b64_json" else (),
        )
        optional_params = config_class.map_openai_params(non_default_params=non_default_params, optional_params={})
    elif custom_llm_provider == "vertex_ai":
        supported_params = ["n", "size"]
        """
        All params here: https://console.cloud.google.com/vertex-ai/publishers/google/model-garden/imagegeneration?project=adroit-crow-413218
        """
        _check_valid_arg(supported_params=supported_params)
        if n is not None:
            optional_params["sampleCount"] = int(n)

        # Map OpenAI size parameter to Vertex AI aspectRatio
        if size is not None:
            optional_params["aspectRatio"] = _map_openai_size_to_vertex_ai_aspect_ratio(size)

    openai_params: Final[list[str]] = (
        list(provider_supported_params) if provider_config is not None else list(default_params.keys())
    )

    optional_params = add_provider_specific_params_to_optional_params(
        optional_params=optional_params,
        passed_params=passed_params,
        custom_llm_provider=custom_llm_provider or "",
        openai_params=openai_params,
        additional_drop_params=additional_drop_params,
    )
    # remove keys with None or empty dict/list values to avoid sending empty payloads
    optional_params = {
        k: v
        for k, v in _without_dropped_extra_body_params(optional_params, additional_drop_params).items()
        if v is not None and (not isinstance(v, (dict, list)) or len(v) > 0)
    }
    return optional_params


_FLOAT_ONLY_EMBEDDING_PROVIDERS: Final = frozenset({"vertex_ai", "gemini", "triton", "databricks"})


def get_optional_params_embeddings(
    # 2 optional params
    model: str,
    user: str | None = None,
    encoding_format: str | None = None,
    dimensions: int | None = None,
    custom_llm_provider: str = "",
    drop_params: bool | None = None,
    additional_drop_params: list[str] | None = None,
    allowed_openai_params: list[str] | None = None,
    *,
    best_effort: object = None,
    **kwargs,
):
    # Lazy load get_supported_openai_params
    get_supported_openai_params: Final[_SupportedOpenAIParamsGetter] = litellm_utils.get_supported_openai_params

    # retrieve all parameters passed to the function
    passed_params: Final = locals()
    passed_params.pop("custom_llm_provider", None)
    passed_params.pop("best_effort")
    drop_params = normalize_drop_params(drop_params, best_effort=best_effort)
    special_params: Final = {
        k: v
        for k, v in (as_str_mapping(_OPAQUE_VALUE.validate_python(passed_params.pop("kwargs"))) or {}).items()
        if _should_drop_param(k=k, additional_drop_params=additional_drop_params) is False
    }
    provider_kwargs: Final = {
        k: v
        for k, v in kwargs.items()
        if _should_drop_param(k=k, additional_drop_params=additional_drop_params) is False
    }

    passed_params.pop("drop_params", None)
    passed_params.pop("additional_drop_params", None)
    passed_params.pop("allowed_openai_params", None)
    # Remove function objects from passed_params to avoid JSON serialization errors
    passed_params.pop("get_supported_openai_params", None)

    def _check_valid_arg(supported_params: Collection[str] | None):
        if supported_params is None:
            return
        unsupported_params: Final[dict[str, object]] = {}
        for k in non_default_params:
            if k not in supported_params:
                unsupported_params[k] = non_default_params[k]
        if unsupported_params:
            if litellm.drop_params is True or (drop_params is not None and drop_params is True):
                _warn_dropped_params(unsupported_params, model, custom_llm_provider)
            else:
                raise UnsupportedParamsError(
                    status_code=500,
                    message=f"{custom_llm_provider} does not support parameters: {unsupported_params}, for model={model}. To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n",
                )

    non_default_params: Final = PreProcessNonDefaultParams.embedding_pre_process_non_default_params(
        passed_params=passed_params,
        special_params=special_params,
        custom_llm_provider=custom_llm_provider,
        additional_drop_params=additional_drop_params,
        model=model,
    )

    if custom_llm_provider in _FLOAT_ONLY_EMBEDDING_PROVIDERS and non_default_params.get("encoding_format") == "float":
        non_default_params.pop("encoding_format")

    provider_config: BaseEmbeddingConfig | None = None

    optional_params = {}
    if custom_llm_provider in LlmProviders._member_map_.values():
        provider_config = ProviderConfigManager.get_provider_embedding_config(
            model=model,
            provider=LlmProviders(custom_llm_provider),
        )

    if provider_config is not None:
        supported_params: list[str] | None = provider_config.get_supported_openai_params(model=model)
        _check_valid_arg(supported_params=supported_params)
        optional_params = provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )
        # Provider-only params (e.g. Cohere input_type) are not in
        # OPENAI_EMBEDDING_PARAMS, so embedding_pre_process drops them from
        # non_default_params before map_openai_params. Restore only those extras
        # from passed_params — skip OPENAI_EMBEDDING_PARAMS to avoid duplicating
        # values already mapped (e.g. dimensions -> output_dimension).
        if supported_params:
            for param in supported_params:
                if param in OPENAI_EMBEDDING_PARAMS:
                    continue
                if param in passed_params and passed_params[param] is not None and param not in optional_params:
                    optional_params[param] = passed_params[param]
    ## raise exception if non-default value passed for non-openai/azure embedding calls
    elif custom_llm_provider == "openai":
        # 'dimensions` is only supported in `text-embedding-3` and later models
        if (
            model is not None
            and "text-embedding-3" not in model
            and "dimensions" in non_default_params
            and "dimensions" not in allowed_openai_param_names(allowed_openai_params)
        ):
            # Honor drop_params (per-call) and litellm.drop_params (global) the same
            # way `_check_valid_arg` does above. The raised error message itself
            # tells users to set `drop_params=True`, so respect it here.
            if litellm.drop_params is True or drop_params is True:
                _warn_dropped_params(("dimensions",), model, custom_llm_provider)
                non_default_params.pop("dimensions", None)
            else:
                raise UnsupportedParamsError(
                    status_code=500,
                    message="Setting dimensions is not supported for OpenAI `text-embedding-3` and later models. To drop it from the call, set `litellm.drop_params = True`.",
                )
        optional_params = non_default_params
    elif custom_llm_provider == "triton":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.TritonEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )
    elif custom_llm_provider == "databricks":
        supported_params = get_supported_openai_params(
            model=model or "",
            custom_llm_provider="databricks",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.DatabricksEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params, optional_params={}
        )

    elif custom_llm_provider == "nvidia_nim":
        supported_params = get_supported_openai_params(
            model=model or "",
            custom_llm_provider="nvidia_nim",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.nvidiaNimEmbeddingConfig.map_openai_params(
            non_default_params=non_default_params, optional_params={}, kwargs=provider_kwargs
        )
    elif custom_llm_provider == "vertex_ai" or custom_llm_provider == "gemini":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="vertex_ai",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        (
            optional_params,
            _,
        ) = litellm.VertexAITextEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params, optional_params={}, kwargs=provider_kwargs
        )
    elif custom_llm_provider == "lm_studio":
        supported_params = litellm.LmStudioEmbeddingConfig().get_supported_openai_params()
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.LmStudioEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params, optional_params={}
        )
    elif custom_llm_provider == "bedrock":
        # if dimensions is in non_default_params -> pass it for model=bedrock/amazon.titan-embed-text-v2
        if "amazon.titan-embed-text-v1" in model:
            object: (
                AmazonTitanG1Config
                | AmazonTitanMultimodalEmbeddingG1Config
                | AmazonTitanV2Config
                | BedrockCohereEmbeddingConfig
                | TwelveLabsMarengoEmbeddingConfig
                | AmazonNovaEmbeddingConfig
            ) = litellm.AmazonTitanG1Config()
        elif "amazon.titan-embed-image-v1" in model:
            object = litellm.AmazonTitanMultimodalEmbeddingG1Config()
        elif "amazon.titan-embed-text-v2:0" in model:
            object = litellm.AmazonTitanV2Config()
        elif "cohere.embed" in model:
            object = litellm.BedrockCohereEmbeddingConfig()
        elif "twelvelabs" in model or "marengo" in model:
            object = litellm.TwelveLabsMarengoEmbeddingConfig(model=model)
        elif "nova" in model.lower():
            object = litellm.AmazonNovaEmbeddingConfig()
            if (
                "encoding_format" in non_default_params
                and non_default_params["encoding_format"] not in object.servable_encoding_formats
            ):
                _check_valid_arg(
                    supported_params=[
                        param for param in object.get_supported_openai_params() if param != "encoding_format"
                    ]
                )
        else:  # unmapped model
            supported_params = []
            _check_valid_arg(supported_params=supported_params)
            return {**provider_kwargs}

        supported_params = object.get_supported_openai_params()
        _check_valid_arg(supported_params=supported_params)
        optional_params = object.map_openai_params(non_default_params=non_default_params, optional_params={})
    elif custom_llm_provider == "mistral":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="mistral",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.MistralEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params, optional_params={}, model=model
        )
    elif custom_llm_provider == "jina_ai":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="jina_ai",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.JinaAIEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )
    elif custom_llm_provider == "voyage":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="voyage",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        if litellm.VoyageContextualEmbeddingConfig.is_contextualized_embeddings(model):
            optional_params = litellm.VoyageContextualEmbeddingConfig().map_openai_params(
                non_default_params=non_default_params,
                optional_params={},
                model=model,
                drop_params=drop_params if drop_params is not None else False,
            )
        elif litellm.VoyageMultimodalEmbeddingConfig.is_multimodal_embeddings(model):
            optional_params = litellm.VoyageMultimodalEmbeddingConfig().map_openai_params(
                non_default_params=non_default_params,
                optional_params={},
                model=model,
                drop_params=drop_params if drop_params is not None else False,
            )
        else:
            optional_params = litellm.VoyageEmbeddingConfig().map_openai_params(
                non_default_params=non_default_params,
                optional_params={},
                model=model,
                drop_params=drop_params if drop_params is not None else False,
            )
        return {**optional_params, **provider_kwargs}
    elif custom_llm_provider == "sap":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="sap",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.GenAIHubEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )
    elif custom_llm_provider == "infinity":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="infinity",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.InfinityEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )

        return {**optional_params, **provider_kwargs}

    elif custom_llm_provider == "fireworks_ai":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="fireworks_ai",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.FireworksAIEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params, optional_params={}, model=model
        )
    elif custom_llm_provider == "sambanova":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="sambanova",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.SambaNovaEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )
    elif custom_llm_provider == "ovhcloud":
        supported_params = get_supported_openai_params(
            model=model,
            custom_llm_provider="ovhcloud",
            request_type="embeddings",
        )
        _check_valid_arg(supported_params=supported_params)
        optional_params = litellm.OVHCloudEmbeddingConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=drop_params if drop_params is not None else False,
        )

    elif custom_llm_provider == "ollama":
        if "dimensions" in non_default_params:
            optional_params["dimensions"] = non_default_params.pop("dimensions")
        if len(non_default_params.keys()) > 0:
            if litellm.drop_params is True or drop_params is True:  # drop the unsupported non-default values
                _warn_dropped_params(non_default_params, model, custom_llm_provider)
                non_default_params.clear()
            else:
                raise UnsupportedParamsError(
                    status_code=500,
                    message=f"Setting {non_default_params} is not supported by {custom_llm_provider}. To drop it from the call, set `litellm.drop_params = True`.",
                )
    elif (
        custom_llm_provider != "openai"
        and custom_llm_provider != "azure"
        and custom_llm_provider not in litellm.openai_compatible_providers
    ):
        if len(non_default_params.keys()) > 0:
            if litellm.drop_params is True or drop_params is True:  # drop the unsupported non-default values
                _warn_dropped_params(non_default_params, model, custom_llm_provider)
                non_default_params.clear()
            else:
                raise UnsupportedParamsError(
                    status_code=500,
                    message=f"Setting {non_default_params} is not supported by {custom_llm_provider}. To drop it from the call, set `litellm.drop_params = True`.",
                )
        else:
            optional_params = non_default_params
    else:
        optional_params = non_default_params

    final_params = add_provider_specific_params_to_optional_params(
        optional_params=optional_params,
        passed_params=passed_params,
        custom_llm_provider=custom_llm_provider,
        openai_params=list(DEFAULT_EMBEDDING_PARAM_VALUES.keys()),
        additional_drop_params=additional_drop_params,
    )

    if "extra_body" in final_params and not final_params["extra_body"]:
        final_params.pop("extra_body", None)

    return final_params


def remove_additional_properties(schema: _SchemaT) -> _SchemaT:
    """
    clean out 'additionalProperties = False'. Causes vertexai/gemini OpenAI API Schema errors - https://github.com/langchain-ai/langchainjs/issues/5240

    Relevant Issues: https://github.com/BerriAI/litellm/issues/6136, https://github.com/BerriAI/litellm/issues/6088
    """
    if isinstance(schema, dict):
        # Remove the 'additionalProperties' key if it exists and is set to False
        if "additionalProperties" in schema and schema["additionalProperties"] is False:
            del schema["additionalProperties"]

        # Recursively process all dictionary values
        for key, value in schema.items():
            remove_additional_properties(value)

    elif isinstance(schema, list):
        # Recursively process all items in the list
        for item in schema:
            remove_additional_properties(item)

    return schema


_remove_additional_properties = remove_additional_properties


_SCHEMA_NAME_MAPS: Final = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
)


def remove_strict_from_schema(schema: _SchemaT) -> _SchemaT:
    """
    Relevant Issues: https://github.com/BerriAI/litellm/issues/6136, https://github.com/BerriAI/litellm/issues/6088
    """
    if isinstance(schema, dict):
        schema.pop("strict", None)
        for key, value in schema.items():
            if key in _SCHEMA_NAME_MAPS and isinstance(value, dict):
                for named_schema in value.values():
                    remove_strict_from_schema(named_schema)
            else:
                remove_strict_from_schema(value)

    elif isinstance(schema, list):
        for item in schema:
            remove_strict_from_schema(item)

    return schema


_remove_strict_from_schema = remove_strict_from_schema


def remove_json_schema_refs(schema: _SchemaT, max_depth: int = 10) -> _SchemaT:
    """
    Remove JSON schema reference fields like '$id' and '$schema' that can cause issues with some providers.

    These fields are used for schema validation but can cause problems when the schema references
    are not accessible to the provider's validation system.

    Args:
        schema: The schema object to clean (dict, list, or other)
        max_depth: Maximum recursion depth to prevent infinite loops (default: 10)

    Relevant Issues: Mistral API grammar validation fails when schema contains $id and $schema references
    """
    if max_depth <= 0:
        return schema

    if isinstance(schema, dict):
        # Remove JSON schema reference fields
        schema.pop("$id", None)
        schema.pop("$schema", None)

        # Recursively process all dictionary values
        for key, value in schema.items():
            remove_json_schema_refs(value, max_depth - 1)

    elif isinstance(schema, list):
        # Recursively process all items in the list
        for item in schema:
            remove_json_schema_refs(item, max_depth - 1)

    return schema


_remove_json_schema_refs = remove_json_schema_refs


def filter_out_litellm_params(
    kwargs: Mapping[str, object], excluding: Collection[str] = frozenset()
) -> dict[str, object]:
    return {key: value for key, value in kwargs.items() if key not in excluding and not is_litellm_owned_kwarg(key)}


class _SupportsStartswith(Protocol):
    def startswith(self, prefix: str, /) -> object: ...


def _provider_supports_vertex_params(custom_llm_provider: object) -> bool:
    if custom_llm_provider in ("vertex_ai", "vertex_ai_beta"):
        return True
    try:
        provider: Final = LlmProviders(custom_llm_provider)
    except ValueError:
        return False
    provider_config: Final = ProviderConfigManager.get_provider_chat_config(model="", provider=provider)
    return bool(getattr(provider_config, "supports_vertex_params", False))


def is_kept_out_of_request_body(name: str, custom_llm_provider: object) -> bool:
    return (
        name == "aws_bedrock_project_id"
        or name.startswith("aws_")
        and custom_llm_provider != "bedrock"
        and not require_attributes(custom_llm_provider, _SupportsStartswith, "startswith").startswith("sagemaker")
        or name == "hf_model_name"
        and custom_llm_provider != "sagemaker"
        or name.startswith("vertex_")
        and not _provider_supports_vertex_params(custom_llm_provider)
    )


class PreProcessNonDefaultParams:
    @staticmethod
    def base_pre_process_non_default_params(
        passed_params: dict[str, object],
        special_params: Mapping[str, object],
        custom_llm_provider: object,
        additional_drop_params: object,
        default_param_values: Mapping[str, object],
        additional_endpoint_specific_params: list[str],
    ) -> dict:
        for k, v in special_params.items():
            if is_kept_out_of_request_body(k, custom_llm_provider):
                continue
            passed_params[k] = v

        # filter out those parameters that were passed with non-default values
        non_default_params: Final = {
            k: v
            for k, v in passed_params.items()
            if (
                k != "model"
                and k != "custom_llm_provider"
                and k != "api_version"
                and k != "drop_params"
                and k != "allowed_openai_params"
                and k != "additional_drop_params"
                and k not in additional_endpoint_specific_params
                and k in default_param_values
                and v != default_param_values[k]
                and _should_drop_param(k=k, additional_drop_params=additional_drop_params) is False
            )
        }

        return non_default_params

    @staticmethod
    def embedding_pre_process_non_default_params(
        passed_params: dict[str, object],
        special_params: Mapping[str, object],
        custom_llm_provider: str,
        additional_drop_params: list[str] | None,
        model: str,
        remove_sensitive_keys: bool = False,
        add_provider_specific_params: bool = False,
    ) -> dict[str, object]:
        non_default_params: Final = PreProcessNonDefaultParams.base_pre_process_non_default_params(
            passed_params=passed_params,
            special_params=special_params,
            custom_llm_provider=custom_llm_provider,
            additional_drop_params=additional_drop_params,
            default_param_values={k: None for k in OPENAI_EMBEDDING_PARAMS},
            additional_endpoint_specific_params=["input"],
        )

        return non_default_params


def pre_process_non_default_params(
    passed_params: dict[str, object],
    special_params: Mapping[str, object],
    custom_llm_provider: str,
    additional_drop_params: list[str] | None,
    model: str,
    remove_sensitive_keys: bool = False,
    add_provider_specific_params: bool = False,
    provider_config: BaseConfig | None = None,
) -> dict[str, object]:
    """
    Pre-process non-default params to a standardized format
    """
    # retrieve all parameters passed to the function

    non_default_params = PreProcessNonDefaultParams.base_pre_process_non_default_params(
        passed_params=passed_params,
        special_params=special_params,
        custom_llm_provider=custom_llm_provider,
        additional_drop_params=additional_drop_params,
        default_param_values=DEFAULT_CHAT_COMPLETION_PARAM_VALUES,
        additional_endpoint_specific_params=["messages"],
    )

    if "response_format" in non_default_params:
        if provider_config is not None:
            non_default_params["response_format"] = provider_config.get_json_schema_from_pydantic_object(
                response_format=non_default_params["response_format"]
            )
        else:
            non_default_params["response_format"] = type_to_response_format_param(
                response_format=non_default_params["response_format"]
            )

    if "tools" in non_default_params and isinstance(
        non_default_params, list
    ):  # fixes https://github.com/BerriAI/litellm/issues/4933
        tools: Final = non_default_params["tools"]
        for tool in tools:  # clean out 'additionalProperties = False'. Causes vertexai/gemini OpenAI API Schema errors - https://github.com/langchain-ai/langchainjs/issues/5240
            tool_function = tool.get("function", {})
            parameters = tool_function.get("parameters", None)
            if parameters is not None:
                new_parameters = copy.deepcopy(parameters)
                if "additionalProperties" in new_parameters and new_parameters["additionalProperties"] is False:
                    new_parameters.pop("additionalProperties", None)
                tool_function["parameters"] = new_parameters

    if add_provider_specific_params:
        non_default_params = add_provider_specific_params_to_optional_params(
            optional_params=non_default_params,
            passed_params=passed_params,
            custom_llm_provider=custom_llm_provider,
            openai_params=list(DEFAULT_CHAT_COMPLETION_PARAM_VALUES.keys()),
            additional_drop_params=additional_drop_params,
        )

    if remove_sensitive_keys:
        non_default_params = remove_sensitive_keys_from_dict(non_default_params)
    return non_default_params


def remove_sensitive_keys_from_dict(d: Mapping[str, object]) -> dict[str, object]:
    """
    Remove sensitive keys from a dictionary
    """
    sensitive_key_phrases: Final = ("key", "secret", "access", "credential")
    result: Final = dict[str, object]()
    pending: Final = [(d, result)]
    while pending:
        source, target = pending.pop()
        for key, value in source.items():
            if (
                any(phrase in key.lower() for phrase in sensitive_key_phrases)
                or key.lower() == "token"
                or key.lower().endswith("_token")
            ):
                continue
            mapping = as_str_mapping(value) if isinstance(value, dict) else None
            if mapping is not None:
                nested = dict[str, object]()
                target[key] = nested
                pending.append((mapping, nested))
            else:
                target[key] = value
    return result


_TOOL_LIST: Final = TypeAdapter(list[object])


def pre_process_optional_params(
    passed_params: dict[str, object],
    non_default_params: dict[str, object],
    custom_llm_provider: str,
    model: str,
    drop_params: bool | None,
) -> dict[str, object]:
    """For .completion(), preprocess optional params"""
    optional_params: dict[str, object] = {}

    common_auth_dict: Final = litellm.common_cloud_provider_auth_params
    if custom_llm_provider in common_auth_dict["providers"]:
        """
        Check if params = ["project", "region_name", "token"]
        and correctly translate for = ["azure", "vertex_ai", "watsonx", "aws"]
        """
        if custom_llm_provider == "azure":
            optional_params = litellm.AzureOpenAIConfig().map_special_auth_params(
                non_default_params=passed_params, optional_params=optional_params
            )
        elif custom_llm_provider == "bedrock":
            optional_params = litellm.AmazonBedrockGlobalConfig().map_special_auth_params(
                non_default_params=passed_params, optional_params=optional_params
            )
        elif custom_llm_provider == "vertex_ai" or custom_llm_provider == "vertex_ai_beta":
            optional_params = litellm.VertexAIConfig().map_special_auth_params(
                non_default_params=passed_params, optional_params=optional_params
            )
        elif custom_llm_provider == "watsonx":
            optional_params = litellm.IBMWatsonXAIConfig().map_special_auth_params(
                non_default_params=passed_params, optional_params=optional_params
            )

    ## raise exception if function calling passed in for a provider that doesn't support it
    if "functions" in non_default_params or "function_call" in non_default_params or "tools" in non_default_params:
        if tools_go_into_prompt(custom_llm_provider):
            if custom_llm_provider == "ollama":
                if "tools" in non_default_params:
                    sent_tools: Final = _TOOL_LIST.validate_python(non_default_params.pop("tools"))
                    non_default_params.pop("tool_choice", None)  # causes ollama requests to hang
                    prompt_tools: Final = tools_without_hosted_mcp(
                        sent_tools, model=model, route=custom_llm_provider, drop_params=bool(drop_params)
                    )
                    if sent_tools and not prompt_tools:
                        return optional_params
                    optional_params["functions_unsupported_model"] = prompt_tools
                elif "functions" in non_default_params:
                    optional_params["functions_unsupported_model"] = non_default_params.pop("functions")
                # ollama actually supports json output
                optional_params["format"] = "json"
                litellm.add_function_to_prompt = True  # so that main.py adds the function call to the prompt
            elif litellm.add_function_to_prompt:  # if user opts to add it to prompt instead
                optional_params["functions_unsupported_model"] = non_default_params.pop(
                    "tools", non_default_params.pop("functions", None)
                )
            else:
                raise UnsupportedParamsError(
                    status_code=500,
                    message=f"Function calling is not supported by {custom_llm_provider}.",
                )

    return optional_params


def tools_go_into_prompt(custom_llm_provider: str | None) -> bool:
    return custom_llm_provider == "ollama"


def _declared_reasoning_efforts(model_info: Mapping[str, object] | None) -> tuple[str, ...]:
    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_reasoning_effort_levels

    return deployment_reasoning_effort_levels(model_info) or ()


def _reasoning_effort_rounding(model_info: Mapping[str, object] | None) -> ReasoningEffortRounding:
    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_reasoning_effort_rounding

    return deployment_reasoning_effort_rounding(model_info)


def _deployment_reasoning_effort_levels(model_info: Mapping[str, object] | None) -> tuple[str, ...] | None:
    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_reasoning_effort_levels

    return deployment_reasoning_effort_levels(model_info)


def _map_params_with_provider_config(
    provider_config: BaseConfig,
    *,
    custom_llm_provider: str,
    non_default_params: dict[str, object],  # mutable-ok: map_openai_params takes the caller's dicts
    optional_params: dict[str, object],  # mutable-ok: map_openai_params fills and returns the caller's dict
    model: str,
    drop_params: bool,
    model_info: Mapping[str, object] | None,
    reasoning_drop_logger: WarningLogger,
    base_model: str | None,
    allowed_openai_params: Sequence[str] | None,
) -> dict[str, object]:  # mutable-ok: get_optional_params keeps building on the mapped params
    if custom_llm_provider == "azure_ai" and isinstance(provider_config, litellm.AzureAIStudioConfig):
        return provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            declared_reasoning_efforts=_declared_reasoning_efforts(model_info),
            reasoning_drop_logger=reasoning_drop_logger,
            base_model=base_model,
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    if isinstance(provider_config, litellm.ZAIChatConfig):
        return provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            reasoning_effort_rounding=_reasoning_effort_rounding(model_info),
            declared_reasoning_efforts=_deployment_reasoning_effort_levels(model_info),
            own_max_output_tokens=own_token_limit(model_info, "max_output_tokens"),
        )
    if isinstance(provider_config, litellm.OpenAIConfig):
        return provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            reasoning_drop_logger=reasoning_drop_logger,
            declared_reasoning_efforts=_declared_reasoning_efforts(model_info),
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    from litellm.llms.openai_like.dynamic_config import MapsAllowedOpenAIParams

    if isinstance(provider_config, MapsAllowedOpenAIParams):
        return provider_config.map_openai_params_allowing(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    return provider_config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=drop_params,
    )


_DROPPED_REASONING_PARAMS: Final = ("reasoning_effort", "thinking")

_DROP_UNREAD_OUTPUT_CONFIG_WARNING: Final = (
    "Dropping `output_config` for model=%s (drop_params=True) because the %s chat transformation does not read it."
)


def is_known_non_reasoning_model(model: str, custom_llm_provider: str | None) -> bool:
    info: Final = lookup_catalog_model_info(model, custom_llm_provider)
    if isinstance(info, ModelInfoLookupMiss) or info.get("supports_reasoning") is True:
        return False
    return info.get("supports_reasoning") is False or info["key"] in GetModelCostMap.loaded_model_cost_map()


def catalog_entry(model: str, custom_llm_provider: str | None) -> Mapping[str, object] | None:
    info: Final = lookup_catalog_model_info(model, custom_llm_provider)
    return None if isinstance(info, ModelInfoLookupMiss) else GetModelCostMap.loaded_model_cost_map().get(info["key"])


def has_catalog_entry(model: str, custom_llm_provider: str | None) -> bool:
    return catalog_entry(model, custom_llm_provider) is not None


def _dropped_reasoning_warning(model: str, custom_llm_provider: str | None) -> str:
    return "".join(
        (
            "Dropping %s=%r for model=%r (drop_params=True) because %s does not support %s for it.",
            (
                ""
                if has_catalog_entry(model, custom_llm_provider)
                else " If the deployment is a reasoning model, set model_info.base_model to its underlying model."
            ),
        )
    )


def _warns_on_dropped_reasoning(value: object, model: str, custom_llm_provider: str | None) -> bool:
    return not (turns_reasoning_off(value) and is_known_non_reasoning_model(model, custom_llm_provider))


def _params_supported_at_api_base(
    supported_params: Iterable[str], unsupported_at_api_base: Collection[str], allowed_openai_params: Iterable[str]
) -> list[str]:  # mutable-ok: _check_valid_arg takes a list
    return [param for param in supported_params if param not in unsupported_at_api_base] + list(allowed_openai_params)


def _chat_params_at_api_base(
    model: str,
    custom_llm_provider: str | None,
    base_model: str | None,
    provider_config: BaseConfig | None,
    bedrock_route: BedrockRoute | None,
    api_base: str | None,
    allowed_openai_params: object,
) -> list[str]:  # mutable-ok: _check_valid_arg takes a list
    return _params_supported_at_api_base(
        _supported_chat_params(model, custom_llm_provider, base_model, provider_config, bedrock_route),
        provider_config.openai_params_unsupported_at_api_base(api_base) if provider_config is not None else (),
        allowed_openai_param_names(allowed_openai_params),
    )


def _chat_provider_config(model: str, custom_llm_provider: str | None, base_model: str | None) -> BaseConfig | None:
    if custom_llm_provider is None or custom_llm_provider not in [provider.value for provider in LlmProviders]:
        return None
    return ProviderConfigManager.get_provider_chat_config(
        model=model,
        provider=LlmProviders(custom_llm_provider),
        base_model=base_model,
    )


def _supported_chat_params(
    model: str,
    custom_llm_provider: str | None,
    base_model: str | None,
    provider_config: BaseConfig | None,
    bedrock_route: BedrockRoute | None,
) -> tuple[str, ...]:
    get_supported_openai_params: Final[_SupportedOpenAIParamsGetter] = litellm_utils.get_supported_openai_params
    supported: Final = (
        litellm.AmazonConverseConfig().get_supported_openai_params(model=model)
        if bedrock_route == "converse"
        and isinstance(provider_config, litellm.AmazonBedrockRuntimeChatCompletionsConfig)
        else get_supported_openai_params(model=model, custom_llm_provider=custom_llm_provider, base_model=base_model)
    )
    if supported is not None:
        return tuple(supported)
    fallback_config: Final = litellm.OpenAIConfig().config_for_openai_compatible_provider(model=model)
    return tuple(fallback_config.get_supported_openai_params(model=model) or ())


def supported_chat_params(
    model: str,
    custom_llm_provider: str,
    base_model: str | None,
    request_params: Mapping[str, object],
    allowed_openai_params: object,
    additional_drop_params: Sequence[str] | None,
    model_info: Mapping[str, object] | None,
    api_base: str | None,
) -> frozenset[str]:
    bedrock_route: Final = (
        _bedrock_route_for_request(model, request_params, additional_drop_params, model_info)
        if custom_llm_provider == "bedrock"
        else None
    )
    return frozenset(
        _chat_params_at_api_base(
            model,
            custom_llm_provider,
            base_model,
            _chat_provider_config(model, custom_llm_provider, base_model),
            bedrock_route,
            api_base,
            allowed_openai_params,
        )
    )


def get_optional_params(
    # use the openai defaults
    # https://platform.openai.com/docs/api-reference/chat/create
    model: str,
    functions: object = None,
    function_call: object = None,
    temperature: object = None,
    top_p: object = None,
    n: object = None,
    stream: object = False,
    stream_options: object = None,
    stop: object = None,
    max_tokens: object = None,
    max_completion_tokens: object = None,
    modalities: object = None,
    prediction: object = None,
    audio: object = None,
    presence_penalty: object = None,
    frequency_penalty: object = None,
    logit_bias: object = None,
    user: object = None,
    custom_llm_provider: str = "",
    response_format: object = None,
    seed: object = None,
    tools: object = None,
    tool_choice: object = None,
    max_retries: object = None,
    logprobs: object = None,
    top_logprobs: object = None,
    extra_headers: object = None,
    api_version: object = None,
    parallel_tool_calls: object = None,
    drop_params: object = None,
    allowed_openai_params: list[str] | None = None,
    reasoning_effort: object = None,
    verbosity: object = None,
    additional_drop_params: list[str] | None = None,
    messages: list[AllMessageValues] | None = None,
    thinking: AnthropicThinkingParam | None = None,
    web_search_options: OpenAIWebSearchOptions | None = None,
    safety_identifier: str | None = None,
    store: bool | None = None,
    prompt_cache_key: str | None = None,
    base_model: str | None = None,
    model_info: Mapping[str, object] | None = None,
    _litellm_reasoning_drop_logger: WarningLogger = verbose_logger,
    _litellm_responses_api_bridge_allowed: bool = True,
    *,
    best_effort: object = None,
    api_base: str | None = None,
    **kwargs: object,
):
    drop_params = normalize_drop_params(drop_params, best_effort=best_effort)  # rebind-ok: normalize before locals()
    passed_params: Final = locals().copy()
    passed_params.pop("best_effort")
    passed_params.pop("api_base")
    passed_params.pop("kwargs")
    special_params: Final = kwargs
    # Remove base_model from passed_params so it doesn't interfere with
    # non_default_params / _check_valid_arg — it's a routing hint, not an
    # OpenAI param.
    passed_params.pop("base_model", None)
    passed_params.pop("model_info", None)
    passed_params.pop("_litellm_reasoning_drop_logger", None)
    passed_params.pop("_litellm_responses_api_bridge_allowed")
    provider_config: Final = _chat_provider_config(model, custom_llm_provider, base_model)
    non_default_params: Final = pre_process_non_default_params(
        passed_params=passed_params,
        special_params=special_params,
        custom_llm_provider=custom_llm_provider,
        additional_drop_params=additional_drop_params,
        model=model,
        provider_config=provider_config,
    )
    optional_params = pre_process_optional_params(
        passed_params=passed_params,
        non_default_params=non_default_params,
        custom_llm_provider=custom_llm_provider,
        model=model,
        drop_params=drop_params,
    )

    def _check_valid_arg(supported_params: list[str]):
        """
        Check if the params passed to completion() are supported by the provider

        Args:
            supported_params: List[str] - supported params from the litellm config
        """
        verbose_logger.info("\nLiteLLM completion() model= %s; provider = %s", model, custom_llm_provider)
        if verbose_logger.isEnabledFor(logging.DEBUG):
            verbose_logger.debug(
                "\nLiteLLM: Non-Default params passed to completion() %s", _debug_params_repr(non_default_params)
            )
        unsupported_params: Final[MappingProxyType[str, object]] = MappingProxyType(
            {
                k: non_default_params[k]
                for k in non_default_params
                if k not in supported_params and k not in PROVIDER_UNVALIDATED_PARAMS and not (k == "n" and n == 1)
            }
        )

        if unsupported_params:
            if litellm.drop_params is True or (drop_params is not None and drop_params is True):
                for k in unsupported_params:
                    non_default_params.pop(k, None)
                _warn_dropped_params(
                    (k for k in unsupported_params if k not in _DROPPED_REASONING_PARAMS), model, custom_llm_provider
                )
                for reasoning_param in _DROPPED_REASONING_PARAMS:
                    if reasoning_param in unsupported_params and _warns_on_dropped_reasoning(
                        unsupported_params[reasoning_param], base_model or model, custom_llm_provider
                    ):
                        _litellm_reasoning_drop_logger.warning(
                            _dropped_reasoning_warning(base_model or model, custom_llm_provider),
                            reasoning_param,
                            unsupported_params[reasoning_param],
                            model,
                            custom_llm_provider,
                            reasoning_param,
                        )
            else:
                raise UnsupportedParamsError(
                    status_code=500,
                    message=f"{custom_llm_provider} does not support parameters: {list(unsupported_params.keys())}, for model={model}. To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to use these params dynamically send allowed_openai_params={list(unsupported_params.keys())} in your request.",
                )

    bedrock_route: Final = (
        _bedrock_route_for_request(
            model,
            {**passed_params, "_litellm_responses_api_bridge_allowed": _litellm_responses_api_bridge_allowed},
            additional_drop_params,
            model_info,
        )
        if custom_llm_provider == "bedrock"
        else None
    )
    supported_params: Final = _chat_params_at_api_base(
        model, custom_llm_provider, base_model, provider_config, bedrock_route, api_base, allowed_openai_params
    )
    _check_valid_arg(supported_params=supported_params)
    ## raise exception if provider doesn't support passed in param
    if custom_llm_provider == "anthropic":
        ## check if unsupported param passed in
        optional_params = litellm.AnthropicConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "anthropic_text":
        optional_params = litellm.AnthropicTextConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
            drop_params=bool(drop_params),
        )
        optional_params = litellm.AnthropicTextConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
            drop_params=bool(drop_params),
        )

    elif custom_llm_provider == "triton":
        optional_params = litellm.TritonConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )

    elif custom_llm_provider == "maritalk":
        optional_params = litellm.MaritalkConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "replicate":
        optional_params = litellm.ReplicateConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "predibase":
        optional_params = litellm.PredibaseConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "huggingface":
        optional_params = litellm.HuggingFaceChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "together_ai":
        optional_params = litellm.TogetherAIChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "vertex_ai" and (
        model in litellm.vertex_chat_models
        or model in litellm.vertex_code_chat_models
        or model in litellm.vertex_text_models
        or model in litellm.vertex_code_text_models
        or model in litellm.vertex_language_models
        or model in litellm.vertex_vision_models
    ):
        optional_params = litellm.VertexGeminiConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )

    elif custom_llm_provider == "gemini":
        optional_params = litellm.GoogleAIStudioGeminiConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    elif custom_llm_provider == "vertex_ai_beta" or (custom_llm_provider == "vertex_ai" and "gemini" in model):
        optional_params = litellm.VertexGeminiConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    elif litellm.VertexAIAnthropicConfig.is_supported_model(model=model, custom_llm_provider=custom_llm_provider):
        optional_params = litellm.VertexAIAnthropicConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "vertex_ai":
        if model in litellm.vertex_mistral_models:
            if "codestral" in model:
                optional_params = litellm.CodestralTextCompletionConfig().map_openai_params(
                    model=model,
                    non_default_params=non_default_params,
                    optional_params=optional_params,
                    drop_params=bool(drop_params),
                )
            else:
                optional_params = litellm.VertexAIMistralConfig().map_openai_params(
                    model=model,
                    non_default_params=non_default_params,
                    optional_params=optional_params,
                    drop_params=bool(drop_params),
                )
        elif model in litellm.vertex_ai_ai21_models:
            optional_params = litellm.VertexAIAi21Config().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
            )
        elif provider_config is not None:
            optional_params = provider_config.map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
            )
        else:  # use generic openai-like param mapping
            optional_params = litellm.VertexAILlama3Config().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
            )

    elif custom_llm_provider == "sagemaker":
        # temperature, top_p, n, stream, stop, max_tokens, n, presence_penalty default to None
        optional_params = litellm.SagemakerConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "bedrock":
        bedrock_model_info: Final[type[BedrockModelInfo]] = litellm_utils.BedrockModelInfo
        bedrock_base_model: Final = bedrock_model_info.get_base_model(model)
        if bedrock_route == "converse" or bedrock_route == "converse_like":
            from litellm.llms.bedrock.common_utils import bedrock_capability_model

            optional_params = litellm.AmazonConverseConfig().map_openai_params(
                model=bedrock_capability_model(model, base_model),
                non_default_params=non_default_params,
                optional_params=optional_params,
                drop_params=bool(drop_params),
                model_info=model_info,
            )
        elif bedrock_route == "openai":
            optional_params = litellm.AmazonBedrockOpenAIConfig().map_openai_params(
                model=model,
                non_default_params=non_default_params,
                optional_params=optional_params,
                drop_params=bool(drop_params),
            )
        elif "anthropic" in bedrock_base_model and bedrock_route == "invoke":
            if bedrock_base_model in litellm.AmazonAnthropicConfig.get_legacy_anthropic_model_names():
                optional_params = litellm.AmazonAnthropicConfig().map_openai_params(
                    non_default_params=non_default_params,
                    optional_params=optional_params,
                    model=model,
                    drop_params=bool(drop_params),
                )
            else:
                optional_params = litellm.AmazonAnthropicClaudeConfig(model_info=model_info).map_openai_params(
                    non_default_params=non_default_params,
                    optional_params=optional_params,
                    model=model,
                    drop_params=bool(drop_params),
                )
        elif provider_config is not None:
            from litellm.llms.bedrock.chat.mantle.transformation import AmazonMantleConfig

            route_config: Final = (
                AmazonMantleConfig(model_info=model_info) if bedrock_route == "mantle" else provider_config
            )
            optional_params = route_config.map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
            )
            if bedrock_route == "claude_platform":
                optional_params = bedrock_model_info.map_claude_platform_auth_params(
                    passed_params=passed_params, optional_params=optional_params
                )
    elif custom_llm_provider == "cloudflare":
        optional_params = litellm.CloudflareChatConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "ollama":
        optional_params = litellm.OllamaConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "ollama_chat":
        optional_params = litellm.OllamaChatConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "nlp_cloud":
        optional_params = litellm.NLPCloudConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )

    elif custom_llm_provider == "petals":
        optional_params = litellm.PetalsConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "deepinfra":
        optional_params = litellm.DeepInfraConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "perplexity" and provider_config is not None:
        optional_params = provider_config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "mistral" or custom_llm_provider == "codestral":
        optional_params = litellm.MistralConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    elif custom_llm_provider == "text-completion-codestral":
        optional_params = litellm.CodestralTextCompletionConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )

    elif custom_llm_provider == "text-completion-inception":
        optional_params = litellm.InceptionTextCompletionConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )

    elif custom_llm_provider == "databricks":
        optional_params = litellm.DatabricksConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "cerebras":
        optional_params = litellm.CerebrasConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "nadir":
        optional_params = litellm.NadirConfig().map_openai_params(  # rebind-ok: same optional_params rebinding every sibling provider branch does
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "xai":
        optional_params = litellm.XAIChatConfig().map_openai_params(
            model=model,
            non_default_params=non_default_params,
            optional_params=optional_params,
        )
    elif custom_llm_provider == "ai21_chat" or custom_llm_provider == "ai21":
        optional_params = litellm.AI21ChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "fireworks_ai":
        optional_params = litellm.FireworksAIConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "volcengine":
        optional_params = litellm.VolcEngineConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "hosted_vllm":
        optional_params = litellm.HostedVLLMChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "vllm":
        optional_params = litellm.VLLMConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "groq":
        optional_params = litellm.GroqChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "bedrock_mantle":
        optional_params = ProviderConfigManager.get_bedrock_mantle_config(model, model_info).map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "deepseek":
        optional_params = litellm.DeepSeekChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "tencent":
        optional_params = litellm.TencentChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "openrouter":
        optional_params = litellm.OpenrouterConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "watsonx":
        optional_params = litellm.IBMWatsonXChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
        # WatsonX-text param check
        for param in passed_params:
            if litellm.IBMWatsonXAIConfig().is_watsonx_text_param(param):
                raise ValueError(
                    f"LiteLLM now defaults to Watsonx's `/text/chat` endpoint. Please use the `watsonx_text` provider instead, to call the `/text/generation` endpoint. Param: {param}"
                )
    elif custom_llm_provider == "watsonx_text":
        optional_params = litellm.IBMWatsonXAIConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    elif custom_llm_provider == "openai":
        optional_params = (
            litellm.openaiOSeriesConfig.map_openai_params(  # pyright: ignore[reportUnknownMemberType]  # the request params arrive as a bare dict
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
                declared_reasoning_efforts=_declared_reasoning_efforts(model_info),
                allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
                reasoning_drop_logger=_litellm_reasoning_drop_logger,
            )
            if litellm.openaiOSeriesConfig.is_model_o_series_model(model=model)
            else litellm.OpenAIGPT5Config().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
                declared_reasoning_efforts=_declared_reasoning_efforts(model_info),
                reasoning_drop_logger=_litellm_reasoning_drop_logger,
            )
            if litellm.OpenAIGPT5Config.is_openai_gpt_5_model(model=model)
            else litellm.OpenAIConfig().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=bool(drop_params),
            )
        )
    elif custom_llm_provider == "nebius":
        optional_params = litellm.NebiusConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
            reasoning_effort_rounding=_reasoning_effort_rounding(model_info),
            declared_reasoning_efforts=_deployment_reasoning_effort_levels(model_info),
            allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
        )
    elif custom_llm_provider == "azure":
        _azure_detection_model: Final = base_model or model
        if litellm.AzureOpenAIO1Config().is_o_series_model(model=_azure_detection_model):
            optional_params = litellm.AzureOpenAIO1Config().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=_azure_detection_model,
                drop_params=bool(drop_params),
                declared_reasoning_efforts=_declared_reasoning_efforts(model_info),
                allowed_openai_params=allowed_openai_param_names(allowed_openai_params),
                reasoning_drop_logger=_litellm_reasoning_drop_logger,
            )
        elif litellm.AzureOpenAIGPT5Config.is_model_gpt_5_model(model=_azure_detection_model):
            optional_params = litellm.AzureOpenAIGPT5Config().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=_azure_detection_model,
                drop_params=bool(drop_params),
                declared_reasoning_efforts=_declared_reasoning_efforts(model_info),
                reasoning_drop_logger=_litellm_reasoning_drop_logger,
            )
        else:
            verbose_logger.debug(
                "Azure optional params - api_version: api_version={}, litellm.api_version={}, os.environ['AZURE_API_VERSION']={}".format(
                    api_version, litellm.api_version, get_secret("AZURE_API_VERSION")
                )
            )
            api_version = (
                api_version
                or litellm.api_version
                or get_secret("AZURE_API_VERSION")
                or litellm.AZURE_DEFAULT_API_VERSION
            )
            optional_params = litellm.AzureOpenAIConfig().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=_azure_detection_model,
                api_version=api_version,
                drop_params=bool(drop_params),
            )
    elif provider_config is not None:
        optional_params = _map_params_with_provider_config(
            provider_config,
            custom_llm_provider=custom_llm_provider,
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
            model_info=model_info,
            reasoning_drop_logger=_litellm_reasoning_drop_logger,
            base_model=base_model,
            allowed_openai_params=allowed_openai_params,
        )
    else:  # assume passing in params for openai-like api
        optional_params = litellm.OpenAILikeChatConfig().map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=bool(drop_params),
        )
    if (litellm.drop_params or drop_params) and custom_llm_provider != "litellm_proxy":
        litellm.AnthropicConfig.maybe_drop_speed_param(
            model=model,
            optional_params=passed_params,
            drop_params=True,
            custom_llm_provider=custom_llm_provider or None,
        )
        if (
            "output_config" in passed_params
            and not _declared_reasoning_efforts(model_info)
            and not (isinstance(provider_config, litellm.AnthropicConfig) or "output_config" in supported_params)
        ):
            litellm.verbose_logger.warning(_DROP_UNREAD_OUTPUT_CONFIG_WARNING, model, custom_llm_provider)
            passed_params.pop("output_config")
    # if user passed in non-default kwargs for specific providers/models, pass them along
    optional_params = add_provider_specific_params_to_optional_params(
        optional_params=optional_params,
        passed_params=passed_params,
        custom_llm_provider=custom_llm_provider,
        openai_params=list(DEFAULT_CHAT_COMPLETION_PARAM_VALUES.keys()),
        additional_drop_params=additional_drop_params,
    )
    if _print_verbose_is_active():
        print_verbose(
            f"Final returned optional params: {_debug_params_repr(redact_credentials_in_payload(optional_params))}"
        )
    optional_params = apply_openai_param_overrides(
        optional_params=optional_params,
        non_default_params=non_default_params,
        allowed_openai_params=allowed_openai_params,
    )

    # Apply nested drops from additional_drop_params
    if additional_drop_params:
        is_nested_path: Final[_NestedPathChecker] = litellm_utils.is_nested_path
        delete_nested_value: Final[_NestedValueDeleter] = litellm_utils.delete_nested_value
        nested_paths: Final = [p for p in additional_drop_params if is_nested_path(p)]
        for path in nested_paths:
            optional_params = delete_nested_value(optional_params, path)

    if thinking is not None and _should_drop_param(k="thinking", additional_drop_params=additional_drop_params):
        from litellm.llms.anthropic.common_utils import drop_clear_thinking_edits_for_model

        drop_clear_thinking_edits_for_model(optional_params, model, custom_llm_provider)

    return optional_params


EXTRA_BODY_ROUTING_KEYS: Final = frozenset({"model"})


LITELLM_ONLY_PARAMS: Final = frozenset(("cache_control_injection_points",))


VECTOR_STORE_ROUTING_PARAMS: Final = frozenset(("vector_store_id", "vector_store_ids"))


def vector_store_params_withheld_from(custom_llm_provider: str) -> frozenset[str]:
    if custom_llm_provider == "litellm_proxy":
        return frozenset()
    if ProviderConfigManager.get_custom_llm_handler(custom_llm_provider) is not None:
        return frozenset()
    return VECTOR_STORE_ROUTING_PARAMS


def header_auth_params(custom_llm_provider: str) -> frozenset[str]:
    if custom_llm_provider != "azure_ai":
        return frozenset()
    from litellm.llms.azure_ai.common_utils import AZURE_ENTRA_CREDENTIAL_PARAM_KEYS

    return AZURE_ENTRA_CREDENTIAL_PARAM_KEYS


def add_provider_specific_params_to_optional_params(
    optional_params: dict,
    passed_params: dict,
    custom_llm_provider: str,
    openai_params: list[str],
    additional_drop_params: Sequence[object] | None = None,
    *,
    use_json_provider_transport: bool = True,
) -> dict:
    """
    Add provider specific params to optional_params
    """
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    calls_through_openai_sdk: Final = custom_llm_provider in [
        "openai",
        "azure",
        "text-completion-openai",
        "bigmodel",
        *litellm.openai_compatible_providers,
    ] or (use_json_provider_transport and JSONProviderRegistry.exists(custom_llm_provider))
    vector_store_params_withheld: Final = vector_store_params_withheld_from(custom_llm_provider)
    if calls_through_openai_sdk:
        # for openai, azure we should pass the extra/passed params within `extra_body` https://github.com/openai/openai-python/blob/ac33853ba10d13ac149b1fa3ca6dba7d613065c9/src/openai/resources/models.py#L46
        if _should_drop_param(k="extra_body", additional_drop_params=additional_drop_params) is False:
            extra_body: Final = dict(passed_params.pop("extra_body", None) or {})
            withheld_params: Final = (
                frozenset[str]()
                if custom_llm_provider == "litellm_proxy"
                else LITELLM_ONLY_PARAMS | vector_store_params_withheld
            )
            for k in passed_params:
                if k not in openai_params and k not in withheld_params and passed_params[k] is not None:
                    extra_body[k] = passed_params[k]
            if not isinstance(optional_params.get("extra_body"), dict):
                optional_params["extra_body"] = {}
            initial_extra_body: Final = {
                **optional_params["extra_body"],
                **extra_body,
            }

            dropped_keys: Final = (
                EXTRA_BODY_ROUTING_KEYS
                | header_auth_params(custom_llm_provider)
                | frozenset(param for param in (additional_drop_params or ()) if isinstance(param, str))
            )
            ensure_extra_body_is_safe: Final = litellm_utils.ensure_extra_body_is_safe
            optional_params["extra_body"] = ensure_extra_body_is_safe(
                extra_body={k: v for k, v in initial_extra_body.items() if k not in dropped_keys}
            )
    else:
        for k in passed_params:
            if k not in openai_params and k not in vector_store_params_withheld and passed_params[k] is not None:
                if _should_drop_param(k=k, additional_drop_params=additional_drop_params):
                    continue
                optional_params[k] = passed_params[k]
    return optional_params


def apply_openai_param_overrides(
    optional_params: dict[str, object],
    non_default_params: dict[str, object],
    allowed_openai_params: Sequence[str] | None,
) -> dict[str, object]:
    """
    If user passes in allowed_openai_params, apply them to optional_params

    These params will get passed as is to the LLM API since the user opted in to passing them in the request

    Only params the caller actually sent are forwarded. Previously this
    function unconditionally wrote `None` for any allowed param missing from
    the request, which then reached the provider SDK as a top-level kwarg it
    did not recognize (e.g. openai SDK raising
    `AsyncCompletions.create() got an unexpected keyword argument 'enable_thinking'`).
    See https://github.com/BerriAI/litellm/issues/25697
    """
    for param in allowed_openai_param_names(allowed_openai_params):
        if param in optional_params:
            continue
        if param not in non_default_params:
            continue
        optional_params[param] = non_default_params.pop(param)
    return optional_params


_apply_openai_param_overrides = apply_openai_param_overrides


PROVIDER_UNVALIDATED_PARAMS: Final = frozenset({"user", "stream_options", "stream", "max_retries"})


def provider_rejectable_params(passed_params: Mapping[str, object]) -> frozenset[str]:
    """The params a provider can actually be rejected for, i.e. the ones _check_valid_arg compares
    against its supported list.

    Anything outside this set never reaches that comparison. Endpoint and transport controls such as
    base_url, timeout, default_headers, organization and deployment_id are not chat completion
    params at all, so a caller filtering on "is this an OpenAI param" would discard configuration the
    request needs while never touching what the provider would have rejected.
    """
    params: Final = dict(passed_params)
    return frozenset(get_non_default_params(params)) - PROVIDER_UNVALIDATED_PARAMS


def get_non_default_params(passed_params: Mapping[str, object]) -> dict:
    # filter out those parameters that were passed with non-default values
    non_default_params: Final = {
        k: v
        for k, v in passed_params.items()
        if (
            k != "model"
            and k != "custom_llm_provider"
            and k in DEFAULT_CHAT_COMPLETION_PARAM_VALUES
            and v != DEFAULT_CHAT_COMPLETION_PARAM_VALUES[k]
        )
    }

    return non_default_params


def calculate_max_parallel_requests(
    max_parallel_requests: int | None,
    rpm: int | None,
    tpm: int | None,
    default_max_parallel_requests: int | None,
) -> int | None:
    """
    Returns the max parallel requests to send to a deployment.

    Used in semaphore for async requests on router.

    Parameters:
    - max_parallel_requests - Optional[int] - max_parallel_requests allowed for that deployment
    - rpm - Optional[int] - requests per minute allowed for that deployment
    - tpm - Optional[int] - tokens per minute allowed for that deployment
    - default_max_parallel_requests - Optional[int] - default_max_parallel_requests allowed for any deployment

    Returns:
    - int or None (if all params are None)

    Order:
    max_parallel_requests > rpm > tpm / 6 (azure formula) > default max_parallel_requests

    Azure RPM formula:
    6 rpm per 1000 TPM
    https://learn.microsoft.com/en-us/azure/ai-services/openai/quotas-limits


    """
    if max_parallel_requests is not None:
        return max_parallel_requests
    elif rpm is not None:
        return rpm
    elif tpm is not None:
        calculated_rpm = int(tpm / 1000 * 6)
        if calculated_rpm == 0:
            calculated_rpm = 1
        return calculated_rpm
    elif default_max_parallel_requests is not None:
        return default_max_parallel_requests
    return None


def get_deployment_order(deployment: Mapping[str, object]) -> int | None:
    """
    Returns the routing order for a deployment.

    Checks litellm_params first (static config), then model_info (dynamic/team
    models added via API where order lives in model_info, not litellm_params).
    """
    litellm_params: Final = cast(Mapping[str, object], deployment.get("litellm_params", {}))
    order: Final = litellm_params.get("order")
    resolved_order: Final = (
        order if order is not None else cast(Mapping[str, object], deployment.get("model_info", {})).get("order")
    )
    # One number for every spelling (`1`, `1.0`, `"1"`, `True`), so orders written different ways
    # sort and compare together; anything else counts as no order.
    if isinstance(resolved_order, bool | int):
        return int(resolved_order)
    if isinstance(resolved_order, float):
        return int(resolved_order) if resolved_order.is_integer() else None
    if isinstance(resolved_order, str) and re.fullmatch(r"[+-]?[0-9]+", resolved_order):
        return int(resolved_order)
    return None


_get_deployment_order = get_deployment_order


def get_order_filtered_deployments(
    healthy_deployments: list[dict[str, object]],
    target_order: int | None = None,
) -> list[dict[str, object]]:
    if target_order is not None:
        return [d for d in healthy_deployments if get_deployment_order(d) == target_order]

    # Default: pick min order group
    _valid_orders: Final[list[int]] = [
        o for deployment in healthy_deployments for o in [get_deployment_order(deployment)] if o is not None
    ]
    min_order: Final[int | None] = min(_valid_orders) if _valid_orders else None

    if min_order is not None:
        filtered_deployments: Final = [
            deployment for deployment in healthy_deployments if get_deployment_order(deployment) == min_order
        ]

        return filtered_deployments
    return healthy_deployments


def _get_model_region(custom_llm_provider: str, litellm_params: LiteLLM_Params) -> str | None:
    """
    Return the region for a model, for a given provider
    """
    if custom_llm_provider == "vertex_ai":
        # check 'vertex_location'
        vertex_ai_location: Final = (
            litellm_params.vertex_location
            or litellm.vertex_location
            or get_secret("VERTEXAI_LOCATION")
            or get_secret("VERTEX_LOCATION")
        )
        if vertex_ai_location is not None and isinstance(vertex_ai_location, str):
            return vertex_ai_location
    elif custom_llm_provider == "bedrock":
        aws_region_name: Final = litellm_params.aws_region_name
        if aws_region_name is not None:
            return aws_region_name
    elif custom_llm_provider == "watsonx":
        watsonx_region_name: Final = litellm_params.watsonx_region_name
        if watsonx_region_name is not None:
            return watsonx_region_name
    return litellm_params.region_name


def is_region_allowed(litellm_params: LiteLLM_Params, allowed_model_region: str) -> bool:
    """
    Return true/false if a deployment is in the EU
    """
    if litellm_params.region_name == allowed_model_region:
        return True
    return False


def get_first_chars_messages(kwargs: object) -> str:
    request: Final = as_str_mapping(kwargs)
    messages: Final = None if request is None else request.get("messages")
    return "" if messages is None else str(messages)[:100]


def count_characters(text: str) -> int:
    # Remove white spaces and count characters
    filtered_text: Final = "".join(char for char in text if not char.isspace())
    return len(filtered_text)


_count_characters = count_characters


class _ResponsesOutputCarrier(Protocol):
    @property
    def output(self) -> object: ...


class _ResponsesContentCarrier(Protocol):
    @property
    def content(self) -> object: ...


class _ResponsesTextCarrier(Protocol):
    @property
    def text(self) -> str: ...


def get_response_string(response_obj: ModelResponse | ModelResponseStream) -> str:
    has_event_type: Final = _has_event_type(response_obj)
    # Handle Responses API streaming events
    if has_event_type and hasattr(response_obj, "response"):
        # This is a Responses API streaming event (e.g., ResponseCreatedEvent, ResponseCompletedEvent)
        # Extract text from the response object's output if available
        responses_api_response: Final[object] = getattr(response_obj, "response", None)
        if responses_api_response and has_attributes(responses_api_response, _ResponsesOutputCarrier, "output"):
            output_list: Final = responses_api_response.output
            # Use list accumulation to avoid O(n^2) string concatenation:
            # repeatedly doing `response_str += part` copies the full string each time
            # because Python strings are immutable, so total work grows with n^2.
            response_output_parts: Final[list[str]] = []
            for output_item in iter_items(output_list):
                # Handle output items with content array
                if has_attributes(output_item, _ResponsesContentCarrier, "content"):
                    for content_part in iter_items(output_item.content):
                        if has_attributes(content_part, _ResponsesTextCarrier, "text"):
                            response_output_parts.append(content_part.text)
                # Handle output items with direct text field
                elif has_attributes(output_item, _ResponsesTextCarrier, "text"):
                    response_output_parts.append(output_item.text)
            return "".join(response_output_parts)

    # Handle Responses API text delta events
    if has_event_type and hasattr(response_obj, "delta"):
        event_type: Final = getattr(response_obj, "type", "")
        if "text.delta" in event_type or "output_text.delta" in event_type:
            delta: Final = getattr(response_obj, "delta", "")
            return delta if isinstance(delta, str) else ""

    # Handle standard ModelResponse and ModelResponseStream
    _choices: Final[list[Choices] | list[StreamingChoices]] = response_obj.choices

    # Use list accumulation to avoid O(n^2) string concatenation across choices
    response_parts: Final[list[str]] = []
    for choice in _choices:
        if isinstance(choice, Choices):
            response_parts.extend(_answer_texts(choice.message))
        elif isinstance(choice, StreamingChoices):
            response_parts.extend(_answer_texts(choice.delta))

    return "".join(response_parts)


def _has_event_type(response_obj: object) -> bool:
    # Pydantic takes microseconds to report a missing attribute, and this runs on every streamed chunk
    if type(response_obj) is ModelResponseStream:
        return "type" in (response_obj.model_extra or {})
    return hasattr(response_obj, "type")


def _answer_texts(payload: Message | Delta) -> tuple[str, ...]:
    content: Final = () if payload.content is None else (str(payload.content),)
    refusal: Final[object] = (
        (payload.model_extra or {}).get("refusal") if type(payload) is Delta else attribute_or_none(payload, "refusal")
    )
    return (*content, refusal) if isinstance(refusal, str) else content


def get_utc_datetime() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def get_max_tokens(model: str) -> int | None:
    """
    Get the maximum number of output tokens allowed for a given model.

    Parameters:
    model (str): The name of the model.

    Returns:
        int: The maximum number of tokens allowed for the given model.

    Raises:
        Exception: If the model is not mapped yet.

    Example:
        >>> get_max_tokens("gpt-4")
        8192
    """

    def _get_max_position_embeddings(model_name: str):
        # Construct the URL for the config.json file
        config_url: Final = f"https://huggingface.co/{model_name}/raw/main/config.json"
        try:
            # Make the HTTP request to get the raw JSON file
            response: Final = litellm.module_level_client.get(config_url, timeout=HF_CONFIG_FETCH_TIMEOUT_SECONDS)
            response.raise_for_status()  # Raise an exception for bad responses (4xx or 5xx)

            # Parse the JSON response
            config_json: Final = _HUGGINGFACE_MODEL_CONFIG.validate_python(response.json())
            # Extract and return the max_position_embeddings
            max_position_embeddings: Final = config_json.get("max_position_embeddings")
            if max_position_embeddings is not None:
                return max_position_embeddings
            else:
                return None
        except Exception:
            return None

    try:
        if model in litellm.model_cost:
            entry: Final = _get_model_info_from_model_cost(model)
            if "max_output_tokens" in entry or entry.get("litellm_provider") in ("coreweave", "wandb"):
                return litellm.model_cost[model].get("max_output_tokens")
        routed_model: Final = model
        plain_model: Final = _strip_api_routing_prefix(routed_model, None)
        from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

        model, custom_llm_provider = resolve_model_and_provider_for_metadata(model=model)
        if custom_llm_provider == "huggingface":
            max_tokens: Final = _get_max_position_embeddings(model_name=model)
            return max_tokens
        registered_models: Final = tuple(
            name
            for name in (model, plain_model, _strip_api_routing_prefix(model, custom_llm_provider))
            if name in litellm.model_cost and (name != routed_model or name == model)
        )
        if not registered_models:
            raise Exception()
        limited_model: Final = next(
            (name for name in registered_models if "max_output_tokens" in litellm.model_cost[name]), None
        )
        return None if limited_model is None else litellm.model_cost[limited_model]["max_output_tokens"]
    except Exception:
        raise Exception(
            f"Model {model} isn't mapped yet. Add it here - https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json"
        )


def _strip_stable_vertex_version(model_name: str) -> str:
    return re.sub(r"-\d+$", "", model_name)


_DATED_SNAPSHOT_SUFFIX: Final = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def _strip_dated_snapshot_suffix(model_name: str) -> str:
    return _DATED_SNAPSHOT_SUFFIX.sub("", model_name)


def _get_base_bedrock_model(model_name: str) -> str:
    """
    Get the base model from the given model name.

    Handle model names like - "us.meta.llama3-2-11b-instruct-v1:0" -> "meta.llama3-2-11b-instruct-v1"
    AND "meta.llama3-2-11b-instruct-v1:0" -> "meta.llama3-2-11b-instruct-v1"
    """
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    return BedrockModelInfo.get_base_model(model_name)


def _strip_openai_finetune_model_name(model_name: str) -> str:
    """
    Strips the organization, custom suffix, and ID from an OpenAI fine-tuned model name.

    input: ft:gpt-3.5-turbo:my-org:custom_suffix:id
    output: ft:gpt-3.5-turbo

    input: ft:gpt-4o-2024-08-06:my-org::id (OpenAI leaves the suffix empty when none was set)
    output: ft:gpt-4o-2024-08-06

    Args:
    model_name (str): The full model name

    Returns:
    str: The stripped model name
    """
    return re.sub(r"(:[^:]*){3}$", "", model_name)


def _strip_model_name(model: str, custom_llm_provider: str | None) -> str:
    if custom_llm_provider and custom_llm_provider in ["bedrock", "bedrock_converse"]:
        stripped_bedrock_model: Final = _get_base_bedrock_model(model_name=model)
        return stripped_bedrock_model
    elif (
        custom_llm_provider
        and (custom_llm_provider == "vertex_ai" or custom_llm_provider == "gemini")
        or custom_llm_provider
        and (custom_llm_provider == "databricks")
    ):
        strip_version: Final = _strip_stable_vertex_version(model_name=model)
        return strip_version
    elif "ft:" in model:
        strip_finetune: Final = _strip_openai_finetune_model_name(model_name=model)
        return strip_finetune
    else:
        return _strip_dated_snapshot_suffix(model_name=model)


_model_cost_lowercase_map: Final[None] = None
_runtime_registered_model_cost: Final[dict[str, dict[str, object]]] = {}  # mutable-ok: main's name, always empty


def _invalidate_model_cost_lowercase_map() -> None:  # pyright: ignore[reportUnusedFunction]  # downstream code calls main's name
    """Compat for main's callers. Use ``changed_in_place()``."""
    changed_in_place()


def get_model_cost_mutation_generation() -> int:
    """Compat for main's callers. Use ``model_cost_version()``."""
    return model_cost_version().writes


def get_model_cost_key(potential_key: str) -> str | None:
    """The key itself when ``litellm.model_cost`` has it, otherwise the key that differs from it only in case."""
    if potential_key in litellm.model_cost:
        return potential_key
    return model_cost_inputs.find_key(litellm.model_cost, potential_key)


_get_model_cost_key = get_model_cost_key


def _get_model_info_from_model_cost(key: str) -> dict[str, object]:
    return litellm.model_cost[key]


def model_cost_row_provider(model: str) -> str | None:
    """The provider named by the model's own ``litellm.model_cost`` row, when it has one."""
    key: Final = get_model_cost_key(model)
    provider: Final = None if key is None else _get_model_info_from_model_cost(key).get("litellm_provider")
    return provider if isinstance(provider, str) else None


def model_cost_row_flag(model: str, flag: str) -> bool | None:
    """What the model's own ``litellm.model_cost`` row says for a true or false field, None when it does not say."""
    key: Final = get_model_cost_key(model)
    value: Final = None if key is None else _get_model_info_from_model_cost(key).get(flag)
    return value if isinstance(value, bool) else None


def _check_provider_match(model_info: dict, custom_llm_provider: str | None) -> bool:
    """
    Check if the model info provider matches the custom provider.

    A missing ``litellm_provider`` key and a ``litellm_provider`` set to
    ``None`` both mean "no specific provider constraint" and are treated
    as a wildcard match. ``register_model`` may persist ``None`` here via
    ``get_model_info`` when a deployment is registered without a provider,
    so normalising the two cases keeps custom pricing applied consistently.
    """
    if custom_llm_provider and (
        model_info.get("litellm_provider") is not None and model_info["litellm_provider"] != custom_llm_provider
    ):
        if (
            custom_llm_provider == "vertex_ai"
            and model_info["litellm_provider"].startswith("vertex_ai")
            or custom_llm_provider == "fireworks_ai"
            and model_info["litellm_provider"].startswith("fireworks_ai")
            or custom_llm_provider.startswith("bedrock")
            and model_info["litellm_provider"].startswith("bedrock")
        ):
            return True
        elif (
            custom_llm_provider == "litellm_proxy"
        ):  # litellm_proxy is a special case, it's not a provider, it's a proxy for the provider
            return True
        elif custom_llm_provider == "azure_ai" and model_info["litellm_provider"] in (
            "azure",
            "openai",
        ):
            # Azure AI also works with azure models
            # as a last attempt if the model is not on Azure AI, Azure then fallback to OpenAI cost
            # tracking the cost is better than attributing 0 cost to it.
            return True
        elif custom_llm_provider == "github":
            # Allow github/<model> aliases to reuse existing provider metadata.
            return True
        elif custom_llm_provider == "nadir":
            return True
        else:
            return False

    return True


from typing_extensions import ReadOnly, TypedDict


@with_config(ConfigDict(extra="allow", strict=True, hide_input_in_errors=True))
class _HuggingFaceModelConfig(TypedDict, total=False):
    max_position_embeddings: ReadOnly[int | None]


_HUGGINGFACE_MODEL_CONFIG: Final = TypeAdapter(_HuggingFaceModelConfig)


class PotentialModelNamesAndCustomLLMProvider(TypedDict):
    split_model: str
    combined_model_name: str
    region_free_combined_model_name: ReadOnly[str]
    stripped_model_name: str
    combined_stripped_model_name: str
    provider_prefixed_model_name: ReadOnly[str]
    custom_llm_provider: str


def cost_map_entry_foreign_provider(entry: Mapping[str, object], custom_llm_provider: str | None) -> str | None:
    provider: Final = entry.get("litellm_provider")
    if not isinstance(provider, str) or _check_provider_match(dict(entry), custom_llm_provider):
        return None
    return provider


def declares_foreign_provider(model_info: Mapping[str, object], model: str, custom_llm_provider: str | None) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider

    return model_info.get("litellm_provider") is not None and (
        cost_map_entry_foreign_provider(model_info, custom_llm_provider or inferred_provider(model)) is not None
    )


def _first_registered_match(
    candidates: Sequence[str], custom_llm_provider: str | None
) -> tuple[str | None, dict[str, object] | None]:
    registered_keys: Final = (key for key in map(get_model_cost_key, candidates) if key is not None)
    entries: Final = ((key, _get_model_info_from_model_cost(key=key)) for key in registered_keys)
    matches: Final = (
        (key, info)
        for key, info in entries
        if _check_provider_match(model_info=info, custom_llm_provider=custom_llm_provider)
    )
    return next(matches, (None, None))


_RESPONSES_ROUTING_PREFIX: Final = "responses/"
_PROVIDERS_WITH_RESPONSES_ROUTING_PREFIX: Final = frozenset(("openai", "azure"))


def _strip_api_routing_prefix(model: str, custom_llm_provider: str | None) -> str:
    if _RESPONSES_ROUTING_PREFIX not in model:
        return model
    provider: Final = custom_llm_provider or model.split("/", 1)[0]
    if provider not in _PROVIDERS_WITH_RESPONSES_ROUTING_PREFIX:
        return model
    provider_prefix: Final = f"{provider}/" if model.startswith(f"{provider}/") else ""
    provider_local_model: Final = model[len(provider_prefix) :]
    return provider_prefix + provider_local_model.removeprefix(_RESPONSES_ROUTING_PREFIX)


def _has_registered_price(candidates: Sequence[str], custom_llm_provider: str | None) -> bool:
    entry: Final = _first_registered_match(candidates, custom_llm_provider)[1]
    return entry is not None and any(
        value is not None and ("cost_per" in field or field == "tiered_pricing") for field, value in entry.items()
    )


def _own_model_cost_names(
    model: str, potential_model_names: PotentialModelNamesAndCustomLLMProvider
) -> tuple[str, ...]:
    return (
        potential_model_names["combined_model_name"],
        model,
        potential_model_names["region_free_combined_model_name"],
        potential_model_names["split_model"],
        potential_model_names["combined_stripped_model_name"],
        potential_model_names["stripped_model_name"],
        potential_model_names["provider_prefixed_model_name"],
    )


def _model_cost_lookup_order(
    model: str, potential_model_names: PotentialModelNamesAndCustomLLMProvider
) -> tuple[str, ...]:
    return (
        *_own_model_cost_names(model, potential_model_names),
        *_provider_catalog_name_of_a_served_id(potential_model_names),
    )


def _provider_catalog_name_of_a_served_id(
    potential_model_names: PotentialModelNamesAndCustomLLMProvider,
) -> tuple[str, ...]:
    provider: Final = potential_model_names["custom_llm_provider"]
    provider_id_prefix: Final = f"{provider}/"
    split_model: Final = potential_model_names["split_model"]
    if not split_model.startswith(provider_id_prefix) or not provider_lists_served_model_ids(provider):
        return ()
    return (split_model.removeprefix(provider_id_prefix),)


def provider_lists_served_model_ids(provider: str) -> bool:
    if provider not in LlmProvidersSet:
        return False
    model_info: Final = ProviderConfigManager.get_provider_model_info(model=None, provider=LlmProviders(provider))
    return model_info is not None and model_info.lists_served_model_ids()


def _plain_model_lookup_order_and_provider(
    model: str,
    potential_model_names: PotentialModelNamesAndCustomLLMProvider,
    requested_provider: str | None,
    own_names_only: bool,
) -> tuple[tuple[str, ...], str | None]:
    plain_model: Final = _strip_api_routing_prefix(model, potential_model_names["custom_llm_provider"] or None)
    if plain_model == model:
        return (), None
    plain_model_names: Final = get_potential_model_names(plain_model, requested_provider)
    names_of: Final = _own_model_cost_names if own_names_only else _model_cost_lookup_order
    return names_of(plain_model, plain_model_names), plain_model_names["custom_llm_provider"]


def _own_names_of_routed_and_plain_model(
    model: str, potential_model_names: PotentialModelNamesAndCustomLLMProvider, custom_llm_provider: str | None
) -> tuple[str, ...]:
    return (
        _own_model_cost_names(model, potential_model_names)
        + _plain_model_lookup_order_and_provider(model, potential_model_names, custom_llm_provider, True)[0]
    )


def potential_model_names_in_lookup_order(model: str, custom_llm_provider: str | None) -> tuple[str, ...]:
    potential_model_names: Final = get_potential_model_names(model=model, custom_llm_provider=custom_llm_provider)
    return (
        _model_cost_lookup_order(model, potential_model_names)
        + _plain_model_lookup_order_and_provider(model, potential_model_names, custom_llm_provider, False)[0]
    )


def _get_model_info_from_generalization(
    candidates: tuple[str, ...], custom_llm_provider: str | None
) -> tuple[str, dict[str, object]] | None:
    """Resolve an unmapped model via the declarative capability generalization rules.

    Tries the model's own name candidates, in the exact lookups' order, and
    returns ``(matched_name, model_info)`` for the first candidate matched by at
    least one capability rule, with ``litellm_provider`` backfilled from the
    provider the caller requested. A served id's catalog name is left out, since it
    names another model. Rules lose to exact entries: if ANY candidate is
    an exact ``litellm.model_cost`` key (necessarily provider-mismatched, or the
    exact lookups would have returned it), the model is known rather than unmapped,
    and resolving it from rules would hand an unpriced rule-derived entry to
    callers whose fallback ladder (e.g. the cost calculator's model-name variants)
    still had a priced exact name to try. O(number of rules); only call after the
    exact lookups have missed.
    """
    if any(get_model_cost_key(candidate) is not None for candidate in candidates):
        return None
    for candidate in candidates:
        generalized_info = match_capability_generalizations(candidate)
        if generalized_info is None:
            continue
        if custom_llm_provider is None:
            return candidate, generalized_info
        return candidate, {**generalized_info, "litellm_provider": custom_llm_provider}
    return None


def unmapped_model_generalization(model: str, custom_llm_provider: str | None) -> Mapping[str, object] | None:
    generalization: Final = _get_model_info_from_generalization(
        _own_names_of_routed_and_plain_model(
            model, get_potential_model_names(model, custom_llm_provider), custom_llm_provider
        ),
        custom_llm_provider,
    )
    return generalization[1] if generalization is not None else None


def mapped_model_fill_missing(key: str, model_info: Mapping[str, object]) -> Mapping[str, object] | None:
    mode: Final = model_info.get("mode", "chat")
    provider: Final = model_info.get("litellm_provider", "")
    if not isinstance(mode, str) or mode not in _BACKFILL_MODES or not isinstance(provider, str):
        return None
    return match_fill_missing_generalizations(key, provider)


def _strip_mantle_region_prefix(model: str) -> str:
    from litellm.llms.bedrock_mantle.common_utils import split_mantle_region_prefix

    return split_mantle_region_prefix(model)[1]


def get_potential_model_names(model: str, custom_llm_provider: str | None) -> PotentialModelNamesAndCustomLLMProvider:
    if custom_llm_provider is None:
        from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

        try:
            split_model, custom_llm_provider = resolve_model_and_provider_for_metadata(model=model)
        except Exception:
            split_model = model
        combined_model_name = model
        stripped_model_name = _strip_model_name(model=model, custom_llm_provider=custom_llm_provider)
        combined_stripped_model_name = stripped_model_name
        provider_prefixed_model_name = model
    elif custom_llm_provider and model.startswith(
        custom_llm_provider + "/"
    ):  # handle case where custom_llm_provider is provided and model starts with custom_llm_provider
        split_model = model.split("/", 1)[1]
        combined_model_name = model
        stripped_model_name = _strip_model_name(model=split_model, custom_llm_provider=custom_llm_provider)
        combined_stripped_model_name = f"{custom_llm_provider}/{stripped_model_name}"
        provider_prefixed_model_name = f"{custom_llm_provider}/{model}"
    else:
        split_model = model
        combined_model_name = f"{custom_llm_provider}/{model}"
        stripped_model_name = _strip_model_name(model=model, custom_llm_provider=custom_llm_provider)
        combined_stripped_model_name = f"{custom_llm_provider}/{stripped_model_name}"
        provider_prefixed_model_name = combined_model_name

    bedrock_arn: Final = (
        split_model
        if custom_llm_provider in ("bedrock", "bedrock_converse") and split_model.startswith("arn:")
        else None
    )
    if custom_llm_provider in ("bedrock", "bedrock_converse"):
        from litellm.llms.bedrock.common_utils import (
            extract_model_name_from_bedrock_arn,
            split_bedrock_region_path,
            strip_bedrock_routing_prefix,
        )

        region_free_bedrock_model: Final = split_bedrock_region_path(split_model)[1]
        split_model = (
            extract_model_name_from_bedrock_arn(region_free_bedrock_model)
            if region_free_bedrock_model.startswith("arn:")
            else strip_bedrock_routing_prefix(split_model)
        )

    region_free_split_model: Final = (
        _strip_mantle_region_prefix(split_model) if custom_llm_provider == "bedrock_mantle" else split_model
    )
    region_free_combined_stripped_model_name: Final = (
        f"bedrock_mantle/{_strip_model_name(model=region_free_split_model, custom_llm_provider=custom_llm_provider)}"
        if custom_llm_provider == "bedrock_mantle"
        else combined_stripped_model_name
    )
    provider_model_info: Final = (
        ProviderConfigManager.get_provider_model_info(
            model=region_free_split_model, provider=LlmProviders(custom_llm_provider)
        )
        if custom_llm_provider in LlmProvidersSet
        else None
    )
    provider_cost_key: Final = (
        provider_model_info.get_model_cost_key(region_free_split_model) if provider_model_info is not None else None
    )

    return PotentialModelNamesAndCustomLLMProvider(
        split_model=region_free_split_model,
        combined_model_name=combined_model_name,
        region_free_combined_model_name=(
            f"bedrock_mantle/{region_free_split_model}"
            if custom_llm_provider == "bedrock_mantle"
            else bedrock_arn or combined_model_name
        ),
        stripped_model_name=stripped_model_name,
        combined_stripped_model_name=region_free_combined_stripped_model_name,
        provider_prefixed_model_name=provider_cost_key or provider_prefixed_model_name,
        custom_llm_provider=cast(str, custom_llm_provider),
    )


_get_potential_model_names = get_potential_model_names


def _get_max_position_embeddings(model_name: str) -> int | None:
    # Construct the URL for the config.json file
    config_url: Final = f"https://huggingface.co/{model_name}/raw/main/config.json"

    try:
        # Make the HTTP request to get the raw JSON file
        response: Final = litellm.module_level_client.get(config_url, timeout=HF_CONFIG_FETCH_TIMEOUT_SECONDS)
        response.raise_for_status()  # Raise an exception for bad responses (4xx or 5xx)

        # Parse the JSON response
        config_json: Final = _HUGGINGFACE_MODEL_CONFIG.validate_python(response.json())

        # Extract and return the max_position_embeddings
        max_position_embeddings: Final = config_json.get("max_position_embeddings")

        if max_position_embeddings is not None:
            return max_position_embeddings
        else:
            return None
    except Exception:
        return None


def _model_cost_row_key(model_info: ModelInfoBase) -> str:
    return model_info["key"]


def _uncached_get_model_info_helper(
    model: str,
    custom_llm_provider: str | None,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    preserve_unset_costs: bool = False,
) -> ModelInfoBase | FailedLookup[ModelInfoBase]:
    return _look_up_model_info(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        api_key=api_key,
        preserve_unset_costs=preserve_unset_costs,
    )


cached_get_model_info_helper: Final = VersionCached(_uncached_get_model_info_helper, row_key=_model_cost_row_key)
_cached_get_model_info_helper = cached_get_model_info_helper


def cached_model_info_for_call(
    model: str, custom_llm_provider: str | None, api_base: str | None, api_key: str | None
) -> ModelInfoBase:
    if not looks_up_model_info_at_runtime(model, custom_llm_provider):
        return cached_get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider)
    return cached_get_model_info_helper(
        model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, api_key=api_key
    )


@VersionCached
def cached_cost_map_key(model: str, custom_llm_provider: str | None) -> str | None:
    try:
        return get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider, catalog_only=True)["key"]
    except Exception:
        return None


def get_provider_info(model: str, custom_llm_provider: str | None) -> ProviderSpecificModelInfo | None:
    ## PROVIDER-SPECIFIC INFORMATION
    # if custom_llm_provider == "predibase":
    #     _model_info["supports_response_schema"] = True
    provider_config: BaseLLMModelInfo | None = None
    if custom_llm_provider and custom_llm_provider in LlmProvidersSet:
        # Check if the provider string exists in LlmProviders enum
        provider_config = ProviderConfigManager.get_provider_model_info(
            model=model, provider=LlmProviders(custom_llm_provider)
        )

    if provider_config:
        return provider_config.get_provider_info(model=model)

    from litellm.llms.openai_like.dynamic_config import provider_info_for_model
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    json_provider: Final = JSONProviderRegistry.get(custom_llm_provider) if custom_llm_provider else None
    if json_provider is None:
        return None
    return provider_info_for_model(model, json_provider) or None


_ABOVE_THRESHOLD_COST_KEY: Final = ABOVE_THRESHOLD_COST_KEY_PATTERN
# TODO: project supports_sampling_params once a deployment's override of it stops leaking onto the shared model row
_PUBLIC_MODEL_INFO_KEYS: Final = frozenset(ModelInfo.__required_keys__ | ModelInfo.__optional_keys__) - {
    "supports_sampling_params",
    "supported_openai_params",
}


def _is_projected_cost_key(cost_key: str, declared_keys: AbstractSet[str]) -> bool:
    return cost_key in declared_keys or _ABOVE_THRESHOLD_COST_KEY.search(cost_key) is not None


def _model_not_mapped_message(model: str, custom_llm_provider: str | None) -> str:
    return (
        f"This model isn't mapped yet. model={model}, custom_llm_provider={custom_llm_provider}. "
        "Add it here - https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json."
    )


def get_model_info_helper(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    catalog_only: bool = False,
    preserve_unset_costs: bool = False,
    exact_key: bool = False,
    own_names_only: bool = False,
) -> ModelInfoBase:
    """
    Helper for 'get_model_info'. Separated out to avoid infinite loop caused by returning 'supported_openai_param's
    """
    looked_up: Final = _look_up_model_info(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        api_key=api_key,
        catalog_only=catalog_only,
        preserve_unset_costs=preserve_unset_costs,
        exact_key=exact_key,
        own_names_only=own_names_only,
    )
    return looked_up.value if isinstance(looked_up, FailedLookup) else looked_up


def _look_up_model_info(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    catalog_only: bool = False,
    preserve_unset_costs: bool = False,
    declared_keys: AbstractSet[str] = frozenset(),
    exact_key: bool = False,
    own_names_only: bool = False,
) -> ModelInfoBase | FailedLookup[ModelInfoBase]:
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_authenticating_provider

    try:
        azure_llms: Final = {**litellm.azure_llms, **litellm.azure_embedding_models}
        if model in azure_llms and not exact_key:
            model = azure_llms[model]
        if custom_llm_provider is not None and custom_llm_provider == "vertex_ai_beta":
            custom_llm_provider = "vertex_ai"
        if custom_llm_provider is not None and custom_llm_provider == "vertex_ai" and not exact_key:
            if "meta/" + model in litellm.vertex_llama3_models:
                model = "meta/" + model
            elif (
                model + "@latest" in litellm.vertex_mistral_models or model + "@latest" in litellm.vertex_ai_ai21_models
            ):
                model = model + "@latest"
        ##########################
        requested_provider: Final = custom_llm_provider or declared_authenticating_provider(model)
        potential_model_names: Final = get_potential_model_names(model=model, custom_llm_provider=requested_provider)

        custom_llm_provider = potential_model_names["custom_llm_provider"]
        model_cost_custom_llm_provider: Final = custom_llm_provider
        #########################
        provider_config: BaseLLMModelInfo | None = None
        if not catalog_only and custom_llm_provider and custom_llm_provider in LlmProvidersSet:
            provider_config = ProviderConfigManager.get_provider_model_info(
                model=model, provider=LlmProviders(custom_llm_provider)
            )
        if provider_config is not None:
            provider_get_model_info: Final = getattr(provider_config, "look_up_model_info", None) or getattr(
                provider_config, "get_model_info", None
            )
            if callable(provider_get_model_info):
                try:
                    provider_model_info: Final = provider_get_model_info(
                        model=ollama_routed_model(model, custom_llm_provider),
                        api_base=api_base,
                        api_key=api_key,
                    )
                    if provider_model_info is not None:
                        return provider_model_info
                except Exception as e:
                    verbose_logger.warning(
                        "Could not get dynamic model info for model=%s, provider=%s; "
                        "falling back to the static cost map: %s",
                        model,
                        custom_llm_provider,
                        e,
                    )

        if (
            not catalog_only
            and custom_llm_provider == "huggingface"
            and not _has_registered_price(
                _own_model_cost_names(model, potential_model_names), model_cost_custom_llm_provider
            )
        ):
            max_tokens: Final = _get_max_position_embeddings(model_name=model)
            return ModelInfoBase(
                key=model,
                max_tokens=max_tokens,
                max_input_tokens=None,
                max_output_tokens=None,
                input_cost_per_token=0,
                output_cost_per_token=0,
                litellm_provider="huggingface",
                mode="chat",
                supports_system_messages=None,
                supports_response_schema=None,
                supports_function_calling=None,
                supports_tool_choice=None,
                supports_assistant_prefill=None,
                supports_prompt_caching=None,
                supports_prompt_cache_breakpoint=None,
                supports_openai_prompt_cache_breakpoint=None,
                supports_bedrock_converse_cache_point=None,
                supports_thinking_cache_preservation=None,
                supports_computer_use=None,
                supports_pdf_input=None,
            )
        else:
            """
            Check if: (in order of specificity)
            1. 'custom_llm_provider/model' in litellm.model_cost. Checks "groq/llama3-8b-8192" if model="llama3-8b-8192" and custom_llm_provider="groq"
            2. 'model' in litellm.model_cost. Checks "gemini-1.5-pro-002" in  litellm.model_cost if model="gemini-1.5-pro-002" and custom_llm_provider=None
            3. 'region_free_combined_model_name' in litellm.model_cost. Checks "bedrock_mantle/anthropic.claude-opus-5-5" if
               model="bedrock_mantle/us-east-1/anthropic.claude-opus-5-5", before 4 reaches the bare Bedrock row. Same as 1 for every other provider.
            4. 'split_model' in litellm.model_cost. Checks "au.anthropic.claude-opus-4-8" in litellm.model_cost if model="bedrock/au.anthropic.claude-opus-4-8"
            5. 'combined_stripped_model_name' in litellm.model_cost. Checks if 'gemini/gemini-1.5-flash' in model map, if 'gemini/gemini-1.5-flash-001' given.
            6. 'stripped_model_name' in litellm.model_cost. Checks if 'ft:gpt-3.5-turbo' in model map, if 'ft:gpt-3.5-turbo:my-org:custom_suffix:id' given.
            7. 'provider_prefixed_model_name' in litellm.model_cost, for providers whose own model ids repeat the
               litellm provider name. Checks "perplexity/perplexity/glm-5.2" if model="perplexity/glm-5.2" and
               custom_llm_provider="perplexity", where 1-6 all read the leading "perplexity/" as the litellm prefix
               and strip it. Tried last so no model that already resolves through 1-6 can change.
            8. 'split_model' without its repeated provider prefix, for an OpenAI-compatible server's own id that
               repeats it, on a provider whose live model list returns the server's own ids. Checks "gpt-5.4-nano" if
               model="openai/openai/gpt-5.4-nano". Tried after 7 for the same reason. Skipped with own_names_only,
               which registering a deployment's row sets, so its model_info never lands on the row 8 names.
            """

            lookup_names: Final = (
                _own_model_cost_names(model, potential_model_names)
                if own_names_only
                else _model_cost_lookup_order(model, potential_model_names)
            )
            routed_lookup: Final = (
                (model, _get_model_info_from_model_cost(key=model))
                if exact_key
                else _first_registered_match(lookup_names, model_cost_custom_llm_provider)
            )
            lookup: Final = (
                routed_lookup
                if exact_key or routed_lookup[1] is not None
                else _first_registered_match(
                    *_plain_model_lookup_order_and_provider(
                        model, potential_model_names, requested_provider, own_names_only
                    )
                )
            )
            key: str | None = lookup[0]
            _model_info: dict[str, Any] | None = lookup[1]

            if _model_info is not None and key is not None:
                _model_info = dict(
                    with_row_configs(
                        _model_info,
                        registered=_registered_fields(_model_info),
                        rule_filled=mapped_model_fill_missing(key, _model_info),
                    )
                )

            if _model_info is None:
                generalization: Final = _get_model_info_from_generalization(
                    _own_names_of_routed_and_plain_model(model, potential_model_names, requested_provider),
                    custom_llm_provider,
                )
                if generalization is not None:
                    key, _model_info = generalization

            if _model_info is None or key is None:
                verbose_logger.debug("model not found in litellm.model_cost, tried: %s", potential_model_names)
                raise ModelNotMappedError(_model_not_mapped_message(model, custom_llm_provider))
            _input_cost_per_token: float | None = _model_info.get("input_cost_per_token")
            if _input_cost_per_token is None and not preserve_unset_costs:
                # default value to 0, be noisy about this
                verbose_logger.debug(
                    "model=%s, custom_llm_provider=%s has no input_cost_per_token in model_cost_map. Defaulting to 0.",
                    model,
                    custom_llm_provider,
                )
                _input_cost_per_token = 0

            _output_cost_per_token: float | None = _model_info.get("output_cost_per_token")
            if _output_cost_per_token is None and not preserve_unset_costs:
                # default value to 0, be noisy about this
                verbose_logger.debug(
                    "model=%s, custom_llm_provider=%s has no output_cost_per_token in model_cost_map. Defaulting to 0.",
                    model,
                    custom_llm_provider,
                )
                _output_cost_per_token = 0

            returned_model_info: Final = ModelInfoBase(
                key=key,
                max_tokens=_model_info.get("max_output_tokens") or _model_info.get("max_input_tokens"),
                max_input_tokens=_model_info.get("max_input_tokens", None),
                max_output_tokens=_model_info.get("max_output_tokens", None),
                input_cost_per_token=_input_cost_per_token,
                input_cost_per_token_flex=_model_info.get("input_cost_per_token_flex", None),
                input_cost_per_token_priority=_model_info.get("input_cost_per_token_priority", None),
                input_cost_per_token_balanced=_model_info.get("input_cost_per_token_balanced", None),
                input_cost_per_token_ultrafast=_model_info.get("input_cost_per_token_ultrafast", None),
                cache_creation_input_token_cost=_model_info.get("cache_creation_input_token_cost", None),
                cache_creation_input_token_cost_above_200k_tokens=_model_info.get(
                    "cache_creation_input_token_cost_above_200k_tokens", None
                ),
                cache_creation_input_token_cost_above_272k_tokens=_model_info.get(
                    "cache_creation_input_token_cost_above_272k_tokens", None
                ),
                cache_creation_input_token_cost_above_272k_tokens_priority=_model_info.get(
                    "cache_creation_input_token_cost_above_272k_tokens_priority", None
                ),
                cache_creation_input_token_cost_above_272k_tokens_flex=_model_info.get(
                    "cache_creation_input_token_cost_above_272k_tokens_flex", None
                ),
                cache_creation_input_token_cost_above_272k_tokens_ultrafast=_model_info.get(
                    "cache_creation_input_token_cost_above_272k_tokens_ultrafast", None
                ),
                cache_creation_input_token_cost_flex=_model_info.get("cache_creation_input_token_cost_flex", None),
                cache_creation_input_token_cost_priority=_model_info.get(
                    "cache_creation_input_token_cost_priority", None
                ),
                cache_creation_input_token_cost_ultrafast=_model_info.get(
                    "cache_creation_input_token_cost_ultrafast", None
                ),
                cache_read_input_token_cost=_model_info.get("cache_read_input_token_cost", None),
                cache_read_input_audio_token_cost=_model_info.get("cache_read_input_audio_token_cost", None),
                cache_read_input_audio_token_cost_flex=_model_info.get("cache_read_input_audio_token_cost_flex", None),
                cache_read_input_audio_token_cost_priority=_model_info.get(
                    "cache_read_input_audio_token_cost_priority", None
                ),
                cache_read_input_audio_token_cost_batches=_model_info.get(
                    "cache_read_input_audio_token_cost_batches", None
                ),
                cache_read_input_image_token_cost_batches=_model_info.get(
                    "cache_read_input_image_token_cost_batches", None
                ),
                explicit_cache_read_input_token_cost=_model_info.get("explicit_cache_read_input_token_cost", None),
                cache_read_input_image_token_cost=_model_info.get("cache_read_input_image_token_cost", None),
                cache_read_input_image_token_cost_priority=_model_info.get(
                    "cache_read_input_image_token_cost_priority", None
                ),
                prompt_cache_min_tokens=_model_info.get("prompt_cache_min_tokens", None),
                cache_read_input_token_cost_above_200k_tokens=_model_info.get(
                    "cache_read_input_token_cost_above_200k_tokens", None
                ),
                cache_read_input_token_cost_above_200k_tokens_priority=_model_info.get(
                    "cache_read_input_token_cost_above_200k_tokens_priority", None
                ),
                cache_read_input_token_cost_above_272k_tokens=_model_info.get(
                    "cache_read_input_token_cost_above_272k_tokens", None
                ),
                cache_read_input_token_cost_above_272k_tokens_priority=_model_info.get(
                    "cache_read_input_token_cost_above_272k_tokens_priority", None
                ),
                cache_read_input_token_cost_above_272k_tokens_flex=_model_info.get(
                    "cache_read_input_token_cost_above_272k_tokens_flex", None
                ),
                cache_read_input_token_cost_above_272k_tokens_ultrafast=_model_info.get(
                    "cache_read_input_token_cost_above_272k_tokens_ultrafast", None
                ),
                cache_read_input_token_cost_above_512k_tokens=_model_info.get(
                    "cache_read_input_token_cost_above_512k_tokens", None
                ),
                cache_read_input_token_cost_flex=_model_info.get("cache_read_input_token_cost_flex", None),
                cache_read_input_token_cost_priority=_model_info.get("cache_read_input_token_cost_priority", None),
                cache_read_input_token_cost_balanced=_model_info.get("cache_read_input_token_cost_balanced", None),
                cache_read_input_token_cost_ultrafast=_model_info.get("cache_read_input_token_cost_ultrafast", None),
                cache_read_input_token_cost_batches=_model_info.get("cache_read_input_token_cost_batches"),
                cache_read_input_token_cost_above_200k_tokens_batches=_model_info.get(
                    "cache_read_input_token_cost_above_200k_tokens_batches"
                ),
                cache_read_input_token_cost_above_272k_tokens_batches=_model_info.get(
                    "cache_read_input_token_cost_above_272k_tokens_batches"
                ),
                cache_creation_input_token_cost_batches=_model_info.get("cache_creation_input_token_cost_batches"),
                cache_creation_input_token_cost_above_200k_tokens_batches=_model_info.get(
                    "cache_creation_input_token_cost_above_200k_tokens_batches"
                ),
                cache_creation_input_token_cost_above_272k_tokens_batches=_model_info.get(
                    "cache_creation_input_token_cost_above_272k_tokens_batches"
                ),
                cache_creation_input_token_cost_above_1hr=_model_info.get(
                    "cache_creation_input_token_cost_above_1hr", None
                ),
                cache_creation_input_token_cost_above_12hr=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr", None
                ),
                cache_creation_input_token_cost_above_12hr_flex=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_flex", None
                ),
                cache_creation_input_token_cost_above_12hr_priority=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_priority", None
                ),
                cache_creation_input_token_cost_above_12hr_above_272k_tokens=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_above_272k_tokens", None
                ),
                cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex", None
                ),
                cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority", None
                ),
                cache_creation_input_token_cost_above_12hr_batches=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_batches", None
                ),
                cache_creation_input_token_cost_above_12hr_ultrafast=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_ultrafast", None
                ),
                cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches", None
                ),
                cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast=_model_info.get(
                    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast", None
                ),
                off_peak_pricing=_model_info.get("off_peak_pricing", None),
                input_cost_per_character=_model_info.get("input_cost_per_character", None),
                input_cost_per_token_above_128k_tokens=_model_info.get("input_cost_per_token_above_128k_tokens", None),
                input_cost_per_token_above_200k_tokens=_model_info.get("input_cost_per_token_above_200k_tokens", None),
                input_cost_per_token_above_200k_tokens_priority=_model_info.get(
                    "input_cost_per_token_above_200k_tokens_priority", None
                ),
                input_cost_per_token_above_272k_tokens=_model_info.get("input_cost_per_token_above_272k_tokens", None),
                input_cost_per_token_above_272k_tokens_priority=_model_info.get(
                    "input_cost_per_token_above_272k_tokens_priority", None
                ),
                input_cost_per_token_above_272k_tokens_flex=_model_info.get(
                    "input_cost_per_token_above_272k_tokens_flex", None
                ),
                input_cost_per_token_above_272k_tokens_ultrafast=_model_info.get(
                    "input_cost_per_token_above_272k_tokens_ultrafast", None
                ),
                input_cost_per_token_above_512k_tokens=_model_info.get("input_cost_per_token_above_512k_tokens", None),
                input_cost_per_query=_model_info.get("input_cost_per_query", None),
                cost_per_second=_model_info.get("cost_per_second", None),
                input_cost_per_second=_model_info.get("input_cost_per_second", None),
                input_cost_per_text_message=_model_info.get("input_cost_per_text_message", None),
                input_cost_per_audio_token=_model_info.get("input_cost_per_audio_token", None),
                input_cost_per_audio_token_flex=_model_info.get("input_cost_per_audio_token_flex", None),
                input_cost_per_audio_token_above_200k_tokens=_model_info.get(
                    "input_cost_per_audio_token_above_200k_tokens", None
                ),
                input_cost_per_audio_token_above_200k_tokens_flex=_model_info.get(
                    "input_cost_per_audio_token_above_200k_tokens_flex", None
                ),
                input_cost_per_audio_token_above_200k_tokens_priority=_model_info.get(
                    "input_cost_per_audio_token_above_200k_tokens_priority", None
                ),
                input_cost_per_audio_token_above_200k_tokens_batches=_model_info.get(
                    "input_cost_per_audio_token_above_200k_tokens_batches", None
                ),
                input_cost_per_audio_token_priority=_model_info.get("input_cost_per_audio_token_priority", None),
                input_cost_per_image_token=_model_info.get("input_cost_per_image_token", None),
                input_cost_per_image_token_priority=_model_info.get("input_cost_per_image_token_priority", None),
                input_cost_per_video_token=_model_info.get("input_cost_per_video_token", None),
                input_cost_per_audio_token_batches=_model_info.get("input_cost_per_audio_token_batches", None),
                input_cost_per_image_token_batches=_model_info.get("input_cost_per_image_token_batches", None),
                input_cost_per_image=_model_info.get("input_cost_per_image", None),
                input_cost_per_audio_per_second=_model_info.get("input_cost_per_audio_per_second", None),
                input_cost_per_video_per_second=_model_info.get("input_cost_per_video_per_second", None),
                input_cost_per_token_batches=_model_info.get("input_cost_per_token_batches"),
                input_cost_per_video_token_batches=_model_info.get("input_cost_per_video_token_batches", None),
                input_cost_per_token_above_200k_tokens_batches=_model_info.get(
                    "input_cost_per_token_above_200k_tokens_batches"
                ),
                input_cost_per_token_above_200k_tokens_flex=_model_info.get(
                    "input_cost_per_token_above_200k_tokens_flex", None
                ),
                input_cost_per_token_above_272k_tokens_batches=_model_info.get(
                    "input_cost_per_token_above_272k_tokens_batches"
                ),
                output_cost_per_token_batches=_model_info.get("output_cost_per_token_batches"),
                output_cost_per_token_above_200k_tokens_batches=_model_info.get(
                    "output_cost_per_token_above_200k_tokens_batches"
                ),
                output_cost_per_token_above_200k_tokens_flex=_model_info.get(
                    "output_cost_per_token_above_200k_tokens_flex", None
                ),
                output_cost_per_token_above_272k_tokens_batches=_model_info.get(
                    "output_cost_per_token_above_272k_tokens_batches"
                ),
                output_cost_per_token=_output_cost_per_token,
                output_cost_per_token_flex=_model_info.get("output_cost_per_token_flex", None),
                output_cost_per_token_priority=_model_info.get("output_cost_per_token_priority", None),
                output_cost_per_token_balanced=_model_info.get("output_cost_per_token_balanced", None),
                output_cost_per_token_ultrafast=_model_info.get("output_cost_per_token_ultrafast", None),
                regional_processing_uplift_multiplier_eu=_model_info.get(
                    "regional_processing_uplift_multiplier_eu", None
                ),
                regional_processing_uplift_multiplier_us=_model_info.get(
                    "regional_processing_uplift_multiplier_us", None
                ),
                fedramp_uplift_multiplier=_model_info.get("fedramp_uplift_multiplier", None),
                background_completion_window_discount_multiplier_2h=_model_info.get(
                    "background_completion_window_discount_multiplier_2h", None
                ),
                background_completion_window_discount_multiplier_8h=_model_info.get(
                    "background_completion_window_discount_multiplier_8h", None
                ),
                regional_endpoint_uplift_multiplier=_model_info.get("regional_endpoint_uplift_multiplier", None),
                output_cost_per_audio_token=_model_info.get("output_cost_per_audio_token", None),
                output_cost_per_character=_model_info.get("output_cost_per_character", None),
                output_cost_per_reasoning_token=_model_info.get("output_cost_per_reasoning_token", None),
                output_cost_per_reasoning_token_flex=_model_info.get("output_cost_per_reasoning_token_flex", None),
                output_cost_per_reasoning_token_priority=_model_info.get(
                    "output_cost_per_reasoning_token_priority", None
                ),
                output_cost_per_token_above_128k_tokens=_model_info.get(
                    "output_cost_per_token_above_128k_tokens", None
                ),
                output_cost_per_character_above_128k_tokens=_model_info.get(
                    "output_cost_per_character_above_128k_tokens", None
                ),
                output_cost_per_token_above_200k_tokens=_model_info.get(
                    "output_cost_per_token_above_200k_tokens", None
                ),
                output_cost_per_token_above_200k_tokens_priority=_model_info.get(
                    "output_cost_per_token_above_200k_tokens_priority", None
                ),
                output_cost_per_token_above_272k_tokens=_model_info.get(
                    "output_cost_per_token_above_272k_tokens", None
                ),
                output_cost_per_token_above_272k_tokens_priority=_model_info.get(
                    "output_cost_per_token_above_272k_tokens_priority", None
                ),
                output_cost_per_token_above_272k_tokens_flex=_model_info.get(
                    "output_cost_per_token_above_272k_tokens_flex", None
                ),
                output_cost_per_token_above_272k_tokens_ultrafast=_model_info.get(
                    "output_cost_per_token_above_272k_tokens_ultrafast", None
                ),
                output_cost_per_token_above_512k_tokens=_model_info.get(
                    "output_cost_per_token_above_512k_tokens", None
                ),
                output_cost_per_second=_model_info.get("output_cost_per_second", None),
                output_cost_per_second_1080p=_model_info.get("output_cost_per_second_1080p", None),
                output_cost_per_video_clip=_model_info.get("output_cost_per_video_clip", None),
                output_cost_per_second_480p=_model_info.get("output_cost_per_second_480p", None),
                output_cost_per_second_720p=_model_info.get("output_cost_per_second_720p", None),
                output_cost_per_second_768p=_model_info.get("output_cost_per_second_768p", None),
                output_cost_per_second_2k=_model_info.get("output_cost_per_second_2k", None),
                output_cost_per_second_4k=_model_info.get("output_cost_per_second_4k", None),
                output_cost_per_video=_model_info.get("output_cost_per_video", None),
                output_cost_per_video_per_second=_model_info.get("output_cost_per_video_per_second", None),
                output_cost_per_image=_model_info.get("output_cost_per_image", None),
                output_cost_per_image_1K=_model_info.get("output_cost_per_image_1K", None),
                output_cost_per_image_2K=_model_info.get("output_cost_per_image_2K", None),
                output_cost_per_billable_unit=_model_info.get("output_cost_per_billable_unit", None),
                output_cost_per_pixel=_model_info.get("output_cost_per_pixel", None),
                output_cost_per_image_token=_model_info.get("output_cost_per_image_token", None),
                output_cost_per_image_token_batches=_model_info.get("output_cost_per_image_token_batches", None),
                output_cost_per_image_token_priority=_model_info.get("output_cost_per_image_token_priority", None),
                output_cost_per_image_token_flex=_model_info.get("output_cost_per_image_token_flex", None),
                output_cost_per_video_token=_model_info.get("output_cost_per_video_token", None),
                output_vector_size=_model_info.get("output_vector_size", None),
                citation_cost_per_token=_model_info.get("citation_cost_per_token", None),
                tiered_pricing=_model_info.get("tiered_pricing", None),
                litellm_provider=_model_info.get("litellm_provider", custom_llm_provider),
                mode=_model_info.get("mode"),
                supported_endpoints=_model_info.get("supported_endpoints", None),
                supports_system_messages=_model_info.get("supports_system_messages", None),
                supports_response_schema=_model_info.get("supports_response_schema", None),
                supports_vision=_model_info.get("supports_vision", None),
                supports_function_calling=_model_info.get("supports_function_calling", None),
                supports_parallel_function_calling=_model_info.get("supports_parallel_function_calling", None),
                supports_tool_choice=_model_info.get("supports_tool_choice", None),
                supports_assistant_prefill=_model_info.get("supports_assistant_prefill", None),
                supports_prompt_caching=_model_info.get("supports_prompt_caching", None),
                supports_prompt_cache_breakpoint=_model_info.get("supports_prompt_cache_breakpoint", None),
                supports_openai_prompt_cache_breakpoint=_model_info.get(
                    "supports_openai_prompt_cache_breakpoint", None
                ),
                supports_bedrock_converse_cache_point=_model_info.get("supports_bedrock_converse_cache_point", None),
                supports_thinking_cache_preservation=_model_info.get("supports_thinking_cache_preservation", None),
                supports_audio_input=_model_info.get("supports_audio_input", None),
                supports_video_input=_model_info.get("supports_video_input", None),
                supports_box_questions=_model_info.get("supports_box_questions", None),
                supports_audio_output=_model_info.get("supports_audio_output", None),
                supports_pdf_input=_model_info.get("supports_pdf_input", None),
                supports_embedding_image_input=_model_info.get("supports_embedding_image_input", None),
                supports_embedding_dimensions=_model_info.get("supports_embedding_dimensions", None),
                supports_embedding_mixed_input=_model_info.get("supports_embedding_mixed_input", None),
                supports_native_streaming=_model_info.get("supports_native_streaming", None),
                supports_native_structured_output=native_structured_output_support(_model_info),
                supports_bedrock_native_structured_output=_model_info.get(
                    "supports_bedrock_native_structured_output", None
                ),
                supports_bedrock_native_structured_output_by_default=bedrock_native_output_default(_model_info),
                supports_web_search=_model_info.get("supports_web_search", None),
                supports_service_tier=_model_info.get("supports_service_tier", None),
                supports_url_context=_model_info.get("supports_url_context", None),
                supports_continuation=_model_info.get("supports_continuation", None),
                supports_reasoning=_model_info.get("supports_reasoning", None),
                supports_adaptive_thinking=_model_info.get("supports_adaptive_thinking", None),
                supports_legacy_thinking=_model_info.get("supports_legacy_thinking", None),
                thinking_always_on=_model_info.get("thinking_always_on", None),
                supports_between_tools_thinking=_model_info.get("supports_between_tools_thinking", None),
                supports_thinking_block_binding=_model_info.get("supports_thinking_block_binding", None),
                thinking_on_by_default=_model_info.get("thinking_on_by_default", None),
                supports_tool_search=_model_info.get("supports_tool_search", None),
                supports_per_turn_control=_model_info.get("supports_per_turn_control", None),
                supports_thinking_token_count=_model_info.get("supports_thinking_token_count", None),
                supports_per_turn_effort=_model_info.get("supports_per_turn_effort", None),
                supports_logprobs=_model_info.get("supports_logprobs", None),
                supports_server_side_fallback=_model_info.get("supports_server_side_fallback", None),
                supports_mid_conversation_system=_model_info.get("supports_mid_conversation_system", None),
                supports_anthropic_thinking_payload=_model_info.get("supports_anthropic_thinking_payload", None),
                supports_anthropic_compaction=_model_info.get("supports_anthropic_compaction", None),
                supports_none_reasoning_effort=_model_info.get("supports_none_reasoning_effort", None),
                supports_minimal_reasoning_effort=_model_info.get("supports_minimal_reasoning_effort", None),
                supports_low_reasoning_effort=_model_info.get("supports_low_reasoning_effort", None),
                supports_xhigh_reasoning_effort=_model_info.get("supports_xhigh_reasoning_effort", None),
                supports_max_reasoning_effort=_model_info.get("supports_max_reasoning_effort", None),
                supports_persistent_reasoning=_model_info.get("supports_persistent_reasoning", None),
                reasoning_effort_levels=_model_info.get("reasoning_effort_levels", None),
                reasoning_modes=_model_info.get("reasoning_modes", None),
                reasoning_contexts=_model_info.get("reasoning_contexts", None),
                default_reasoning_effort=_model_info.get("default_reasoning_effort", None),
                bedrock_output_config_effort_ceiling=_model_info.get("bedrock_output_config_effort_ceiling", None),
                bedrock_converse_supports_strict_tools=_model_info.get("bedrock_converse_supports_strict_tools", None),
                supports_regex_lookaround=_model_info.get("supports_regex_lookaround", None),
                supports_computer_use=_model_info.get("supports_computer_use", None),
                search_context_cost_per_query=_model_info.get("search_context_cost_per_query", None),
                search_queries_cost_per_query=_model_info.get("search_queries_cost_per_query"),
                web_search_billing_unit=_model_info.get("web_search_billing_unit", None),
                search_free_requests=_model_info.get("search_free_requests", None),
                google_maps_grounding_cost_per_query=_model_info.get("google_maps_grounding_cost_per_query", None),
                tpm=_model_info.get("tpm", None),
                rpm=_model_info.get("rpm", None),
                ocr_cost_per_page=_model_info.get("ocr_cost_per_page", None),
                ocr_cost_per_page_batches=_model_info.get("ocr_cost_per_page_batches", None),
                ocr_cost_per_credit=_model_info.get("ocr_cost_per_credit", None),
                annotation_cost_per_page=_model_info.get("annotation_cost_per_page", None),
                annotation_cost_per_page_batches=_model_info.get("annotation_cost_per_page_batches", None),
                ocr_add_on_cost_per_page=_model_info.get("ocr_add_on_cost_per_page", None),
                ocr_query_fields_cost_per_page=_model_info.get("ocr_query_fields_cost_per_page", None),
                provider_specific_entry=_model_info.get("provider_specific_entry", None),
                uses_embed_content=_model_info.get("uses_embed_content", None),
                supports_image_size=_model_info.get("supports_image_size", None),
                supported_audio_formats=_model_info.get("supported_audio_formats", None),
                token_count_framing=_model_info.get("token_count_framing", None),
                token_count_tool_framing=_model_info.get("token_count_tool_framing", None),
                token_count_responses_framing=_model_info.get("token_count_responses_framing", None),
                token_count_responses_tool_framing=_model_info.get("token_count_responses_tool_framing", None),
                token_count_user_turn_framing=_model_info.get("token_count_user_turn_framing", None),
                token_count_tool_call_framing=_model_info.get("token_count_tool_call_framing", None),
                token_count_host_rendered_tool_framing=_model_info.get("token_count_host_rendered_tool_framing", None),
                token_count_thinking_framing=_model_info.get("token_count_thinking_framing", None),
                token_count_non_thinking_framing=_model_info.get("token_count_non_thinking_framing", None),
                token_count_thinking_on_by_default=_model_info.get("token_count_thinking_on_by_default", None),
                token_count_thinking_switches=_model_info.get("token_count_thinking_switches", None),
                token_count_responses_thinking_switches=_model_info.get(
                    "token_count_responses_thinking_switches", None
                ),
                token_count_model=_model_info.get("token_count_model", None),
                token_count_tokenizer=_model_info.get("token_count_tokenizer", None),
                vertex_ai_audio_api=_model_info.get("vertex_ai_audio_api", None),
            )
            cost_entries: Final[Mapping[str, object]] = MappingProxyType(_model_info)
            for cost_key, cost_value in cost_entries.items():
                if cost_key not in returned_model_info and _is_projected_cost_key(cost_key, declared_keys):
                    returned_model_info[cost_key] = cost_value
            return returned_model_info
    except ModelNotMappedError:
        raise
    except Exception as e:
        verbose_logger.debug("Error getting model info: %s", e)
        raise Exception(_model_not_mapped_message(model, custom_llm_provider))


_get_model_info_helper = get_model_info_helper


def _build_model_info(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    catalog_only: bool = False,
) -> ModelInfo | FailedLookup[ModelInfo]:
    supported_openai_params = litellm.get_supported_openai_params(model=model, custom_llm_provider=custom_llm_provider)

    looked_up: Final = _look_up_model_info(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        api_key=api_key,
        catalog_only=catalog_only,
        declared_keys=_PUBLIC_MODEL_INFO_KEYS,
    )
    _model_info: Final = looked_up.value if isinstance(looked_up, FailedLookup) else looked_up

    from litellm.llms.openai_like.dynamic_config import unlisted_chat_model_tool_info

    provider_info: Final = (
        get_provider_info(model=model, custom_llm_provider=custom_llm_provider)
        if custom_llm_provider
        else unlisted_chat_model_tool_info(model, _model_info.get("litellm_provider"))
    )
    if provider_info:
        for key, value in provider_info.items():
            if value is not None and _model_info.get(key) is None:
                _model_info[key] = value

    # if verbose_logger.isEnabledFor(logging.DEBUG):
    # verbose_logger.debug(f"model_info: {_model_info}")

    model_info: Final = ModelInfo(**_model_info, supported_openai_params=supported_openai_params)
    return FailedLookup(model_info) if isinstance(looked_up, FailedLookup) else model_info


def looks_up_model_info_at_runtime(model: str | None, custom_llm_provider: str | None) -> bool:
    provider: Final = custom_llm_provider or (model or "").partition("/")[0]
    return provider in PROVIDERS_WITH_RUNTIME_MODEL_INFO_LOOKUPS


def _reads_bare_row_capabilities(model: str, custom_llm_provider: str | None) -> bool:
    if custom_llm_provider not in OLLAMA_PROVIDERS:
        return True
    from litellm.llms.ollama.common_utils import OllamaModelInfo

    return OllamaModelInfo.is_in_loaded_cost_map(model)


def ollama_routed_model(model: str, custom_llm_provider: object) -> str:
    if custom_llm_provider not in OLLAMA_PROVIDERS or model.partition("/")[0] in OLLAMA_PROVIDERS:
        return model
    return f"{custom_llm_provider}/{model}"


def _model_info_comes_from_a_server(model: str | None, custom_llm_provider: str | None) -> bool:
    provider: Final = custom_llm_provider or (model or "").partition("/")[0]
    return provider in PROVIDERS_WHOSE_MODEL_INFO_COMES_FROM_A_SERVER


def model_info_lookup_api_key(model: str | None, custom_llm_provider: str | None, api_key: str | None) -> str | None:
    return api_key if looks_up_model_info_at_runtime(model, custom_llm_provider) else None


_REQUEST_HEADERS: Final = TypeAdapter(Mapping[str, object])


def _header_mapping(headers: object) -> Mapping[str, object]:
    return _REQUEST_HEADERS.validate_python(headers) if isinstance(headers, Mapping) else {}


def call_headers(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {**_header_mapping(request_kwargs.get("headers")), **_header_mapping(request_kwargs.get("extra_headers"))}


def sent_bearer_credential(headers: object, api_key: object) -> str | None:
    authorizations: Final = tuple(
        value for name, value in _header_mapping(headers).items() if name.lower() == "authorization"
    )
    if not authorizations:
        return api_key if isinstance(api_key, str) and api_key else None
    authorization: Final = authorizations[-1]
    if not isinstance(authorization, str):
        return None
    scheme, _, token = authorization.partition(" ")
    return token.strip() or None if scheme.lower() == "bearer" else None


def _uncached_get_model_info(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> ModelInfo | FailedLookup[ModelInfo]:
    return _build_model_info(model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, api_key=api_key)


_cached_get_model_info: Final = VersionCached(
    _uncached_get_model_info, maxsize=MODEL_INFO_CACHE_SIZE, row_key=_model_cost_row_key
)
_cached_get_server_derived_model_info: Final = VersionCached(
    _uncached_get_model_info,
    maxsize=MODEL_INFO_CACHE_SIZE,
    row_key=_model_cost_row_key,
    refreshed_every=SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS,
)


_cached_server_model_info: Final = VersionCached(
    _build_model_info, maxsize=RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE, row_key=_model_cost_row_key
)


def _uncached_get_catalog_model_info(
    model: str, custom_llm_provider: str | None = None
) -> ModelInfo | FailedLookup[ModelInfo]:
    """``get_model_info`` read from the cost map alone, never asking a provider's server about the model."""
    from litellm.cost.shared.batch_rates import with_batch_rates

    built: Final = _build_model_info(model=model, custom_llm_provider=custom_llm_provider, catalog_only=True)
    return FailedLookup(with_batch_rates(built.value)) if isinstance(built, FailedLookup) else with_batch_rates(built)


get_catalog_model_info: Final = VersionCached(
    _uncached_get_catalog_model_info, maxsize=MODEL_INFO_CACHE_SIZE, row_key=_model_cost_row_key
)


def _uncached_model_info_with_batch_rates(
    model: str, custom_llm_provider: str | None = None, api_base: str | None = None
) -> ModelInfo | FailedLookup[ModelInfo]:
    from litellm.cost.shared.batch_rates import with_batch_rates

    built: Final = _build_model_info(model=model, custom_llm_provider=custom_llm_provider, api_base=api_base)
    return FailedLookup(with_batch_rates(built.value)) if isinstance(built, FailedLookup) else with_batch_rates(built)


_cached_model_info_with_batch_rates: Final = VersionCached(
    _uncached_model_info_with_batch_rates, maxsize=MODEL_INFO_CACHE_SIZE, row_key=_model_cost_row_key
)
_cached_server_derived_model_info_with_batch_rates: Final = VersionCached(
    _uncached_model_info_with_batch_rates,
    maxsize=MODEL_INFO_CACHE_SIZE,
    row_key=_model_cost_row_key,
    refreshed_every=SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS,
)


def get_model_info(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> ModelInfo:
    """
    Get a dict for the maximum tokens (context window), input_cost_per_token, output_cost_per_token  for a given model.

    Parameters:
    - model (str): The name of the model.
    - custom_llm_provider (str | null): the provider used for the model. If provided, used to check if the litellm model info is for that provider.

    Returns:
        dict: A dictionary containing the following information:
            key: Required[str] # the key in litellm.model_cost which is returned
            max_tokens: Required[Optional[int]]
            max_input_tokens: Required[Optional[int]]
            max_output_tokens: Required[Optional[int]]
            input_cost_per_token: Required[float]
            input_cost_per_character: Optional[float]  # only for vertex ai models
            input_cost_per_token_above_128k_tokens: Optional[float]  # only for vertex ai models
            input_cost_per_character_above_128k_tokens: Optional[
                float
            ]  # only for vertex ai models
            input_cost_per_query: Optional[float] # per-request pricing: rerank, search, and Bedrock Marengo embeddings
            input_cost_per_image: Optional[float]  # only for vertex ai models
            input_cost_per_audio_token: Optional[float]
            input_cost_per_audio_per_second: Optional[float]  # only for vertex ai models
            input_cost_per_video_per_second: Optional[float]  # only for vertex ai models
            output_cost_per_token: Required[float]
            output_cost_per_audio_token: Optional[float]
            output_cost_per_character: Optional[float]  # only for vertex ai models
            output_cost_per_token_above_128k_tokens: Optional[
                float
            ]  # only for vertex ai models
            output_cost_per_character_above_128k_tokens: Optional[
                float
            ]  # only for vertex ai models
            output_cost_per_image: Optional[float]
            output_vector_size: Optional[int]
            output_cost_per_video: Optional[float]
            output_cost_per_video_per_second: Optional[float]  # only for vertex ai models
            output_cost_per_audio_per_second: Optional[float]  # only for vertex ai models
            litellm_provider: Required[str]
            mode: Required[
                Literal[
                    "completion", "embedding", "image_generation", "chat", "audio_transcription"
                ]
            ]
            supported_openai_params: Required[Optional[List[str]]]
            supports_system_messages: Optional[bool]
            supports_response_schema: Optional[bool]
            supports_vision: Optional[bool]
            supports_function_calling: Optional[bool]
            supports_tool_choice: Optional[bool]
            supports_prompt_caching: Optional[bool]
            supports_prompt_cache_breakpoint: Optional[bool]
            supports_audio_input: Optional[bool]
            supports_video_input: Optional[bool]
            supports_box_questions: Optional[bool]
            supports_audio_output: Optional[bool]
            supports_pdf_input: Optional[bool]
            supports_web_search: Optional[bool]
            supports_service_tier: Optional[bool]
            supports_url_context: Optional[bool]
            supports_continuation: Optional[bool]
            supports_reasoning: Optional[bool]
    Raises:
        Exception: If the model is not mapped yet.

    Example:
        >>> get_model_info("gpt-4")
        {
            "max_tokens": 8192,
            "input_cost_per_token": 0.00003,
            "output_cost_per_token": 0.00006,
            "litellm_provider": "openai",
            "mode": "chat",
            "supported_openai_params": ["temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty"]
        }
    """
    from litellm.cost.shared.batch_rates import with_batch_rates

    if api_key is not None:
        built: Final = _build_model_info(model, custom_llm_provider, api_base, api_key)
        return with_batch_rates(built.value if isinstance(built, FailedLookup) else built)
    if not _model_info_comes_from_a_server(model, custom_llm_provider):
        return _cached_model_info_with_batch_rates(model, custom_llm_provider)
    if not looks_up_model_info_at_runtime(model, custom_llm_provider):
        return _cached_server_derived_model_info_with_batch_rates(model, custom_llm_provider)
    return _cached_server_derived_model_info_with_batch_rates(model, custom_llm_provider, api_base)


def get_model_info_for_call(
    model: str, custom_llm_provider: str | None, api_base: str | None, api_key: str | None
) -> ModelInfo:
    if not _model_info_comes_from_a_server(model, custom_llm_provider):
        return _cached_get_model_info(model, custom_llm_provider)
    if not looks_up_model_info_at_runtime(model, custom_llm_provider):
        return _cached_get_server_derived_model_info(model, custom_llm_provider)
    return _cached_server_model_info(model, custom_llm_provider, api_base, api_key if api_base else None)


def get_base_model_info_for_call(
    model: str, custom_llm_provider: str | None, api_base: str | None, api_key: str | None
) -> ModelInfo:
    from litellm.llms.ollama.common_utils import OllamaModelInfo

    if custom_llm_provider in OLLAMA_PROVIDERS and OllamaModelInfo.is_named_in_price_map(model):
        return _cached_server_model_info(model, custom_llm_provider, catalog_only=True)
    return get_model_info_for_call(model, custom_llm_provider, api_base, api_key)


def _clear_model_info_caches() -> None:
    _cached_get_model_info.cache_clear()
    _cached_get_server_derived_model_info.cache_clear()
    _cached_server_model_info.cache_clear()
    _cached_model_info_with_batch_rates.cache_clear()
    _cached_server_derived_model_info_with_batch_rates.cache_clear()


get_model_info.cache_clear = _clear_model_info_caches
get_model_info.cache_info = _cached_model_info_with_batch_rates.cache_info


def json_schema_type(python_type_name: str):
    """Converts standard python types to json schema types

    Parameters
    ----------
    python_type_name : str
        __name__ of type

    Returns
    -------
    str
        a standard JSON schema type, "string" if not recognized.
    """
    python_to_json_schema_types: Final = {
        str.__name__: "string",
        int.__name__: "integer",
        float.__name__: "number",
        bool.__name__: "boolean",
        list.__name__: "array",
        dict.__name__: "object",
        "NoneType": "null",
    }

    return python_to_json_schema_types.get(python_type_name, "string")


class _SignatureParameterDefault(Protocol):
    @property
    def default(self) -> object: ...
    @property
    def empty(self) -> object: ...


def _has_no_default(param: _SignatureParameterDefault) -> bool:
    return param.default == param.empty


class _NamedAnnotation(Protocol):
    @property
    def __name__(self) -> str: ...


def _annotation_name(param: object) -> str:
    return require_attributes(attribute_or_none(param, "annotation"), _NamedAnnotation, "__name__").__name__


def function_to_dict(input_function: Callable[..., object]) -> dict:
    """Using type hints and numpy-styled docstring,
    produce a dictionary usable for OpenAI function calling

    Parameters
    ----------
    input_function : function
        A function with a numpy-style docstring

    Returns
    -------
    dictionnary
        A dictionnary to add to the list passed to `functions` parameter of `litellm.completion`
    """
    # Get function name and docstring
    try:
        import inspect
        from ast import literal_eval

        from numpydoc.docscrape import NumpyDocString
    except Exception as e:
        raise e

    name: Final = input_function.__name__
    docstring: Final = inspect.getdoc(input_function)
    numpydoc: Final = NumpyDocString(docstring)
    description: Final = "\n".join([s.strip() for s in numpydoc["Summary"]])

    # Get function parameters and their types from annotations and docstring
    parameters: Final = {}
    required_params: Final = []
    param_info: Final = inspect.signature(input_function).parameters

    for param_name, param in param_info.items():
        if hasattr(param, "annotation"):
            param_type = json_schema_type(_annotation_name(param))
        else:
            param_type = None
        param_description = None
        param_enum = None

        # Try to extract param description from docstring using numpydoc
        for param_data in numpydoc["Parameters"]:
            if param_data.name == param_name:
                if hasattr(param_data, "type"):
                    # replace type from docstring rather than annotation
                    param_type = param_data.type
                    if "optional" in param_type:
                        param_type = param_type.split(",")[0]
                    elif "{" in param_type:
                        # may represent a set of acceptable values
                        # translating as enum for function calling
                        try:
                            param_enum = str(list(iter_items(_OPAQUE_VALUE.validate_python(literal_eval(param_type)))))
                            param_type = "string"
                        except Exception:
                            pass
                    param_type = json_schema_type(param_type)
                param_description = "\n".join([s.strip() for s in param_data.desc])

        param_dict = {
            "type": param_type,
            "description": param_description,
            "enum": param_enum,
        }

        parameters[param_name] = {k: v for k, v in param_dict.items() if isinstance(v, str)}

        # Check if the parameter has no default value (i.e., it's required)
        if _has_no_default(param):
            required_params.append(param_name)

    # Create the dictionary
    result: Final = {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": parameters,
        },
    }

    # Add "required" key if there are required parameters
    if required_params:
        result["parameters"]["required"] = required_params

    return result


def modify_url(original_url: httpx.URL | str, new_path: str):
    url: Final = httpx.URL(original_url)
    modified_url: Final = url.copy_with(path=new_path)
    return str(modified_url)


def load_test_model(
    model: str,
    custom_llm_provider: str = "",
    api_base: str = "",
    prompt: str = "",
    num_calls: int = 0,
    force_timeout: int = 0,
):
    test_prompt = "Hey, how's it going"
    test_calls = 100
    if prompt:
        test_prompt = prompt
    if num_calls:
        test_calls = num_calls
    messages: Final = [[{"role": "user", "content": test_prompt}] for _ in range(test_calls)]
    start_time: Final = time.time()
    try:
        litellm.batch_completion(
            model=model,
            messages=messages,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            force_timeout=force_timeout,
        )
        end_time = time.time()
        response_time = end_time - start_time
        return {
            "total_response_time": response_time,
            "calls_made": 100,
            "status": "success",
            "exception": None,
        }
    except Exception as e:
        end_time = time.time()
        response_time = end_time - start_time
        return {
            "total_response_time": response_time,
            "calls_made": 100,
            "status": "failed",
            "exception": e,
        }


def get_provider_fields(custom_llm_provider: str) -> list[ProviderField]:
    """Return the fields required for each provider"""

    if custom_llm_provider == "databricks":
        return litellm.DatabricksConfig().get_required_params()

    elif custom_llm_provider == "ollama":
        return litellm.OllamaConfig().get_required_params()

    elif custom_llm_provider == "azure_ai":
        return litellm.AzureAIStudioConfig().get_required_params()

    else:
        return []


def create_proxy_transport_and_mounts():
    proxies: Final = {key: None if url is None else Proxy(url=url) for key, url in get_environment_proxies().items()}

    sync_proxy_mounts: Final[dict[str, httpx.HTTPTransport]] = {}
    async_proxy_mounts: Final[dict[str, httpx.AsyncHTTPTransport]] = {}

    # Retrieve NO_PROXY environment variable
    no_proxy: Final = os.getenv("NO_PROXY", None)
    no_proxy_urls: Final = no_proxy.split(",") if no_proxy else []

    for key, proxy in proxies.items():
        if proxy is None:
            sync_proxy_mounts[key] = httpx.HTTPTransport()
            async_proxy_mounts[key] = httpx.AsyncHTTPTransport()
        else:
            sync_proxy_mounts[key] = httpx.HTTPTransport(proxy=proxy)
            async_proxy_mounts[key] = httpx.AsyncHTTPTransport(proxy=proxy)

    for url in no_proxy_urls:
        sync_proxy_mounts[url] = httpx.HTTPTransport()
        async_proxy_mounts[url] = httpx.AsyncHTTPTransport()

    return sync_proxy_mounts, async_proxy_mounts


_ALTERNATE_KEY_ENV_VARS: Final = {
    "COHERE_API_KEY": ("CO_API_KEY",),
    "FEATHERLESS_AI_API_KEY": ("FEATHERLESS_API_KEY",),
    "OPENROUTER_API_KEY": ("OR_API_KEY",),
    "PERPLEXITYAI_API_KEY": ("PERPLEXITY_API_KEY",),
    "REPLICATE_API_KEY": ("REPLICATE_API_TOKEN",),
    "VOLCENGINE_API_KEY": ("ARK_API_KEY",),
    "VOYAGE_API_KEY": ("VOYAGE_AI_API_KEY", "VOYAGE_AI_TOKEN"),
}


def validate_environment(
    model: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    api_version: str | None = None,
) -> dict:
    """
    Checks if the environment variables are valid for the given model.

    Args:
        model (Optional[str]): The name of the model. Defaults to None.
        api_key (Optional[str]): If the user passed in an api key, of their own.

    Returns:
        dict: A dictionary containing the following keys:
            - keys_in_environment (bool): True if all the required keys are present in the environment, False otherwise.
            - missing_keys (List[str]): A list of missing keys in the environment.
    """
    keys_in_environment = False
    missing_keys: list[str] = []

    if model is None:
        return {
            "keys_in_environment": keys_in_environment,
            "missing_keys": missing_keys,
        }
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        _, custom_llm_provider = resolve_model_and_provider_for_metadata(model=model)
    except Exception:
        custom_llm_provider = None

    if custom_llm_provider:
        if custom_llm_provider == "openai":
            if "OPENAI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("OPENAI_API_KEY")
        elif custom_llm_provider == "azure":
            if "AZURE_API_BASE" in os.environ and "AZURE_API_VERSION" in os.environ and "AZURE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.extend(["AZURE_API_BASE", "AZURE_API_VERSION", "AZURE_API_KEY"])
        elif custom_llm_provider == "anthropic":
            if "ANTHROPIC_API_KEY" in os.environ or "ANTHROPIC_AUTH_TOKEN" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("ANTHROPIC_API_KEY")
        elif custom_llm_provider == "cohere":
            if "COHERE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("COHERE_API_KEY")
        elif custom_llm_provider == "replicate":
            if "REPLICATE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("REPLICATE_API_KEY")
        elif custom_llm_provider == "openrouter":
            if "OPENROUTER_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("OPENROUTER_API_KEY")
        elif custom_llm_provider == "vercel_ai_gateway":
            if "VERCEL_AI_GATEWAY_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("VERCEL_AI_GATEWAY_API_KEY")
        elif custom_llm_provider == "edenai":
            if "EDENAI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("EDENAI_API_KEY")
        elif custom_llm_provider == "datarobot":
            if "DATAROBOT_API_TOKEN" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("DATAROBOT_API_TOKEN")
        elif custom_llm_provider == "vertex_ai":
            if "VERTEXAI_PROJECT" in os.environ and "VERTEXAI_LOCATION" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.extend(["VERTEXAI_PROJECT", "VERTEXAI_LOCATION"])
        elif custom_llm_provider == "huggingface":
            if "HUGGINGFACE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("HUGGINGFACE_API_KEY")
        elif custom_llm_provider == "ai21":
            if "AI21_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("AI21_API_KEY")
        elif custom_llm_provider == "together_ai":
            if any(name in os.environ for name in TOGETHER_AI_API_KEY_ENV_VARS):
                keys_in_environment = True
            else:
                missing_keys.append("TOGETHERAI_API_KEY")
        elif custom_llm_provider == "aleph_alpha":
            if "ALEPH_ALPHA_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("ALEPH_ALPHA_API_KEY")
        elif custom_llm_provider == "baseten":
            if "BASETEN_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("BASETEN_API_KEY")
        elif custom_llm_provider == "nlp_cloud":
            if "NLP_CLOUD_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NLP_CLOUD_API_KEY")
        elif custom_llm_provider == "bedrock" or custom_llm_provider == "sagemaker":
            if ("AWS_ACCESS_KEY_ID" in os.environ and "AWS_SECRET_ACCESS_KEY" in os.environ) or (
                # IAM role, profile, or web identity auth don't require access keys
                "AWS_ROLE_ARN" in os.environ
                or "AWS_PROFILE" in os.environ
                or "AWS_WEB_IDENTITY_TOKEN_FILE" in os.environ
                or "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI" in os.environ  # ECS task role
                or "AWS_CONTAINER_CREDENTIALS_FULL_URI" in os.environ  # ECS/Fargate full URI credential delivery
            ):
                keys_in_environment = True
            else:
                missing_keys.append("AWS_ACCESS_KEY_ID")
                missing_keys.append("AWS_SECRET_ACCESS_KEY")
        elif custom_llm_provider in ["ollama", "ollama_chat"]:
            if "OLLAMA_API_BASE" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("OLLAMA_API_BASE")
        elif custom_llm_provider == "anyscale":
            if "ANYSCALE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("ANYSCALE_API_KEY")
        elif custom_llm_provider == "deepinfra":
            if "DEEPINFRA_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("DEEPINFRA_API_KEY")
        elif custom_llm_provider == "clf_ai_gateway":
            if "CLF_AI_GATEWAY_API_KEY" in os.environ:
                keys_in_environment = True  # rebind-ok: the result accumulates across the provider chain
            else:
                missing_keys.append("CLF_AI_GATEWAY_API_KEY")
        elif custom_llm_provider == "featherless_ai":
            if "FEATHERLESS_AI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("FEATHERLESS_AI_API_KEY")
        elif custom_llm_provider == "gemini":
            if ("GOOGLE_API_KEY" in os.environ) or ("GEMINI_API_KEY" in os.environ):
                keys_in_environment = True
            else:
                missing_keys.append("GOOGLE_API_KEY")
                missing_keys.append("GEMINI_API_KEY")
        elif custom_llm_provider == "gnani" and not os.environ.get("GNANI_API_KEY"):
            missing_keys.append("GNANI_API_KEY")
        elif custom_llm_provider == "groq":
            if "GROQ_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("GROQ_API_KEY")
        elif custom_llm_provider == "nvidia_nim":
            if "NVIDIA_NIM_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NVIDIA_NIM_API_KEY")
        elif custom_llm_provider == "cerebras":
            if "CEREBRAS_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("CEREBRAS_API_KEY")
        elif custom_llm_provider == "nadir":
            if "NADIR_API_KEY" in os.environ:
                keys_in_environment = True  # rebind-ok: same flag rebinding every sibling provider branch does
            else:
                missing_keys.append("NADIR_API_KEY")
        elif custom_llm_provider == "xai":
            if "XAI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("XAI_API_KEY")
        elif custom_llm_provider == "ai21_chat":
            if "AI21_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("AI21_API_KEY")
        elif custom_llm_provider == "volcengine":
            if "VOLCENGINE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("VOLCENGINE_API_KEY")
        elif custom_llm_provider == "codestral" or custom_llm_provider == "text-completion-codestral":
            if "CODESTRAL_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("CODESTRAL_API_KEY")
        elif custom_llm_provider == "inception" or custom_llm_provider == "text-completion-inception":
            if "INCEPTION_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("INCEPTION_API_KEY")
        elif custom_llm_provider == "deepseek":
            if "DEEPSEEK_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("DEEPSEEK_API_KEY")
        elif custom_llm_provider == "tencent":
            if "TENCENT_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("TENCENT_API_KEY")
        elif custom_llm_provider == "mistral":
            if "MISTRAL_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("MISTRAL_API_KEY")
        elif custom_llm_provider == "palm":
            if "PALM_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("PALM_API_KEY")
        elif custom_llm_provider == "perplexity":
            if "PERPLEXITYAI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("PERPLEXITYAI_API_KEY")
        elif custom_llm_provider == "voyage":
            if "VOYAGE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("VOYAGE_API_KEY")
        elif custom_llm_provider == "infinity":
            if "INFINITY_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("INFINITY_API_KEY")
        elif custom_llm_provider == "fireworks_ai":
            if (
                "FIREWORKS_AI_API_KEY" in os.environ
                or "FIREWORKS_API_KEY" in os.environ
                or "FIREWORKSAI_API_KEY" in os.environ
                or "FIREWORKS_AI_TOKEN" in os.environ
            ):
                keys_in_environment = True
            else:
                missing_keys.append("FIREWORKS_AI_API_KEY")
        elif custom_llm_provider == "cloudflare":
            if "CLOUDFLARE_API_KEY" in os.environ and (
                "CLOUDFLARE_ACCOUNT_ID" in os.environ or "CLOUDFLARE_API_BASE" in os.environ
            ):
                keys_in_environment = True
            else:
                missing_keys.append("CLOUDFLARE_API_KEY")
                missing_keys.append("CLOUDFLARE_API_BASE")
        elif custom_llm_provider == "novita":
            if "NOVITA_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NOVITA_API_KEY")
        elif custom_llm_provider == "nebius":
            if "NEBIUS_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NEBIUS_API_KEY")
        elif custom_llm_provider == "coreweave":
            if not any(os.environ.get(name) for name in _provider_api_key_env_vars(custom_llm_provider)):
                missing_keys.append("FORGE_API_KEY")
        elif custom_llm_provider == "wandb":
            if "WANDB_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("WANDB_API_KEY")
        elif custom_llm_provider in ("dashscope", "qwencloud", "qwen_ai_platform"):
            if f"{custom_llm_provider.upper()}_API_KEY" in os.environ or "DASHSCOPE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append(f"{custom_llm_provider.upper()}_API_KEY")
        elif custom_llm_provider == "modelscope":
            if "MODELSCOPE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("MODELSCOPE_API_KEY")
        elif custom_llm_provider == "moonshot":
            if "MOONSHOT_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("MOONSHOT_API_KEY")
    else:
        ## openai - chatcompletion + text completion
        if (
            model in litellm.open_ai_chat_completion_models
            or model in litellm.open_ai_text_completion_models
            or model in litellm.open_ai_embedding_models
            or model.startswith("gpt-image")
        ):
            if "OPENAI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("OPENAI_API_KEY")
        ## anthropic
        elif model in litellm.anthropic_models:
            if "ANTHROPIC_API_KEY" in os.environ or "ANTHROPIC_AUTH_TOKEN" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("ANTHROPIC_API_KEY")
        ## cohere
        elif model in litellm.cohere_models:
            if "COHERE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("COHERE_API_KEY")
        ## replicate
        elif model in litellm.replicate_models:
            if "REPLICATE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("REPLICATE_API_KEY")
        ## openrouter
        elif model in litellm.openrouter_models:
            if "OPENROUTER_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("OPENROUTER_API_KEY")
        ## vercel_ai_gateway
        elif model in litellm.vercel_ai_gateway_models:
            if "VERCEL_AI_GATEWAY_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("VERCEL_AI_GATEWAY_API_KEY")
        ## edenai
        elif model in litellm.edenai_models:
            if "EDENAI_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("EDENAI_API_KEY")
        ## datarobot
        elif model in litellm.datarobot_models:
            if "DATAROBOT_API_TOKEN" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("DATAROBOT_API_TOKEN")
        ## vertex - text + chat models
        elif (
            model in litellm.vertex_chat_models
            or model in litellm.vertex_text_models
            or model in litellm.models_by_provider["vertex_ai"]
        ):
            if "VERTEXAI_PROJECT" in os.environ and "VERTEXAI_LOCATION" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.extend(["VERTEXAI_PROJECT", "VERTEXAI_LOCATION"])
        ## huggingface
        elif model in litellm.huggingface_models:
            if "HUGGINGFACE_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("HUGGINGFACE_API_KEY")
        ## ai21
        elif model in litellm.ai21_models:
            if "AI21_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("AI21_API_KEY")
        ## aleph_alpha
        elif model in litellm.aleph_alpha_models:
            if "ALEPH_ALPHA_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("ALEPH_ALPHA_API_KEY")
        ## baseten
        elif model in litellm.baseten_models:
            if "BASETEN_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("BASETEN_API_KEY")
        ## nlp_cloud
        elif model in litellm.nlp_cloud_models:
            if "NLP_CLOUD_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NLP_CLOUD_API_KEY")
        elif model in litellm.novita_models:
            if "NOVITA_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NOVITA_API_KEY")
        elif model in litellm.nebius_models:
            if "NEBIUS_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("NEBIUS_API_KEY")
        elif model in litellm.wandb_models:
            if "WANDB_API_KEY" in os.environ:
                keys_in_environment = True
            else:
                missing_keys.append("WANDB_API_KEY")
        ## together_ai
        elif f"together_ai/{model}" in litellm.together_ai_models:
            if any(name in os.environ for name in TOGETHER_AI_API_KEY_ENV_VARS):
                keys_in_environment = True
            else:
                missing_keys.append("TOGETHERAI_API_KEY")

    def filter_missing_keys(keys: list[str], exclude_pattern: str) -> list[str]:
        """Filter out keys that contain the exclude_pattern (case insensitive)."""
        return [key for key in keys if exclude_pattern not in key.lower()]

    missing_keys = [  # rebind-ok: narrows the list like the filters below
        key for key in missing_keys if not any(name in os.environ for name in _ALTERNATE_KEY_ENV_VARS.get(key, ()))
    ]

    if api_key is not None:
        missing_keys = filter_missing_keys(missing_keys, "api_key")

    if api_base is not None:
        missing_keys = filter_missing_keys(missing_keys, "api_base")

    if api_version is not None:
        missing_keys = filter_missing_keys(missing_keys, "api_version")

    if len(missing_keys) == 0:  # no missing keys
        keys_in_environment = True

    return {"keys_in_environment": keys_in_environment, "missing_keys": missing_keys}


def acreate(*args: object, **kwargs: object):  ## Thin client to handle the acreate langchain call
    return litellm.acompletion(*args, **kwargs)


def valid_model(model: str):
    try:
        # for a given model name, check if the user has the right permissions to access the model
        if model in litellm.open_ai_chat_completion_models or model in litellm.open_ai_text_completion_models:
            openai.models.retrieve(model)
        else:
            messages: Final = [{"role": "user", "content": "Hello World"}]
            litellm.completion(model=model, messages=messages)
    except Exception:
        raise BadRequestError(message="", model=model, llm_provider="")


def check_valid_key(model: str, api_key: str):
    """
    Checks if a given API key is valid for a specific model by making a litellm.completion call with max_tokens=10

    Args:
        model (str): The name of the model to check the API key against.
        api_key (str): The API key to be checked.

    Returns:
        bool: True if the API key is valid for the model, False otherwise.
    """
    messages: Final = [{"role": "user", "content": "Hey, how's it going?"}]
    try:
        with without_global_fallbacks():
            litellm.completion(model=model, messages=messages, api_key=api_key, max_tokens=10)
        return True
    except AuthenticationError:
        return False
    except Exception:
        return False


def should_retry(status_code: int) -> bool:
    """
    Retries on 408, 409, 429 and 500 errors.

    Any client error in the 400-499 range that isn't explicitly handled (such as 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found, etc.) would not trigger a retry.

    Reimplementation of openai's should retry logic, since that one can't be imported.
    https://github.com/openai/openai-python/blob/af67cfab4210d8e497c05390ce14f39105c77519/src/openai/_base_client.py#L639
    """
    # If the server explicitly says whether or not to retry, obey.
    # Retry on request timeouts.
    if status_code == 408:
        return True

    # Retry on lock timeouts.
    if status_code == 409:
        return True

    # Retry on rate limits.
    if status_code == 429:
        return True

    # Retry internal errors.
    if status_code >= 500:
        return True

    return False


_should_retry = should_retry


def _get_retry_after_from_exception_header(
    response_headers: Mapping[str, str] | None = None,
):
    """
    Reimplementation of openai's calculate retry after, since that one can't be imported.
    https://github.com/openai/openai-python/blob/af67cfab4210d8e497c05390ce14f39105c77519/src/openai/_base_client.py#L631
    """
    try:
        import email  # openai import

        # About the Retry-After header: https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers/Retry-After
        #
        # <http-date>". See https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers/Retry-After#syntax for
        # details.
        if response_headers is not None:
            retry_header: Final = response_headers.get("retry-after", "")
            try:
                retry_after = int(retry_header)
            except Exception:
                retry_date_tuple: Final = email.utils.parsedate_tz(retry_header)
                if retry_date_tuple is None:
                    retry_after = -1
                else:
                    retry_date: Final = email.utils.mktime_tz(retry_date_tuple)
                    retry_after = int(retry_date - time.time())
        else:
            retry_after = -1

        return retry_after

    except Exception:
        retry_after = -1


def calculate_retry_after(
    remaining_retries: int,
    max_retries: int,
    response_headers: httpx.Headers | None = None,
    min_timeout: int = 0,
) -> float | int:
    retry_after: Final = _get_retry_after_from_exception_header(response_headers)

    # Add some jitter (default JITTER is 0.75 - so upto 0.75s)
    jitter: Final = JITTER * random.random()

    # If the API asks us to wait a certain amount of time (and it's a reasonable amount), just do what it says.
    if retry_after is not None and 0 < retry_after <= 60:
        return retry_after + jitter

    # Calculate exponential backoff
    num_retries: Final = max_retries - remaining_retries
    sleep_seconds = INITIAL_RETRY_DELAY * pow(2.0, num_retries)

    # Make sure sleep_seconds is boxed between min_timeout and MAX_RETRY_DELAY
    sleep_seconds = max(sleep_seconds, min_timeout)
    sleep_seconds = min(sleep_seconds, MAX_RETRY_DELAY)

    return sleep_seconds + jitter


_calculate_retry_after = calculate_retry_after


# custom prompt helper function
def register_prompt_template(
    model: str,
    roles: Mapping[str, object] = {},
    initial_prompt_value: str = "",
    final_prompt_value: str = "",
    tokenizer_config: dict = {},
):
    """
    Register a prompt template to follow your custom format for a given model

    Args:
        model (str): The name of the model.
        roles (dict): A dictionary mapping roles to their respective prompt values.
        initial_prompt_value (str, optional): The initial prompt value. Defaults to "".
        final_prompt_value (str, optional): The final prompt value. Defaults to "".

    Returns:
        dict: The updated custom prompt dictionary.
    Example usage:
    ```
    import litellm
    litellm.register_prompt_template(
            model="llama-2",
        initial_prompt_value="You are a good assistant" # [OPTIONAL]
            roles={
            "system": {
                "pre_message": "[INST] <<SYS>>\n", # [OPTIONAL]
                "post_message": "\n<</SYS>>\n [/INST]\n" # [OPTIONAL]
            },
            "user": {
                "pre_message": "[INST] ", # [OPTIONAL]
                "post_message": " [/INST]" # [OPTIONAL]
            },
            "assistant": {
                "pre_message": "\n" # [OPTIONAL]
                "post_message": "\n" # [OPTIONAL]
            }
        }
        final_prompt_value="Now answer as best you can:" # [OPTIONAL]
    )
    ```
    """
    complete_model: Final = model
    potential_models: Final = [complete_model]
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        model = resolve_model_and_provider_for_metadata(model=model)[0]
        potential_models.append(model)
    except Exception:
        pass
    if tokenizer_config:
        for m in potential_models:
            litellm.known_tokenizer_config[m] = {
                "tokenizer": tokenizer_config,
                "status": "success",
            }
    else:
        for m in potential_models:
            litellm.custom_prompt_dict[m] = {
                "roles": roles,
                "initial_prompt_value": initial_prompt_value,
                "final_prompt_value": final_prompt_value,
            }

    return litellm.custom_prompt_dict


def mock_stream_usage_chunk(model_response: ModelResponseStream, model: str, prompt_tokens: int) -> ModelResponseStream:
    return ModelResponseStream(
        id=model_response.id,
        choices=[],
        model=model,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT,
            total_tokens=prompt_tokens + DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT,
        ),
    )


def mock_stream_tool_calls_chunk(
    model_response: ModelResponseStream, mock_tool_calls: Sequence[Mapping[str, object]], n: int | None
) -> ModelResponseStream:
    tool_calls: Final = [
        {"type": "function", **tool_call, "id": tool_call.get("id") or str(uuid.uuid4()), "index": index}
        for index, tool_call in enumerate(mock_tool_calls)
    ]
    return ModelResponseStream(
        id=model_response.id,
        model=model_response.model,
        choices=[
            StreamingChoices(
                index=choice_index,
                delta=Delta(role="assistant", content="", tool_calls=tool_calls if choice_index == 0 else None),
            )
            for choice_index in range(n or 1)
        ],
    )


def mock_completion_streaming_obj(
    model_response: ModelResponseStream,
    mock_response: str | MockException | ModelResponseStream,
    model: str,
    n: int | None = None,
    prompt_tokens: int | None = None,
    tool_calls_chunk: ModelResponseStream | None = None,
) -> Iterator[ModelResponseStream]:
    if isinstance(mock_response, litellm.MockException):
        raise mock_response
    if isinstance(mock_response, ModelResponseStream):
        yield mock_response
        return
    for i in range(0, len(mock_response), 3):
        completion_obj = Delta(role="assistant", content=mock_response[i : i + 3])
        if n is None:
            model_response.choices[0].delta = completion_obj
        else:
            _all_choices = []
            for j in range(n):
                _streaming_choice = litellm.utils.StreamingChoices(
                    index=j,
                    delta=litellm.utils.Delta(role="assistant", content=mock_response[i : i + 3]),
                )
                _all_choices.append(_streaming_choice)
            model_response.choices = _all_choices
        yield model_response
    if tool_calls_chunk is not None:
        yield tool_calls_chunk
    if prompt_tokens is not None:
        yield mock_stream_usage_chunk(model_response, model=model, prompt_tokens=prompt_tokens)


async def async_mock_completion_streaming_obj(
    model_response: ModelResponseStream,
    mock_response: str | MockException | ModelResponseStream,
    model: str,
    n: int | None = None,
    prompt_tokens: int | None = None,
    tool_calls_chunk: ModelResponseStream | None = None,
) -> AsyncIterator[ModelResponseStream]:
    if isinstance(mock_response, litellm.MockException):
        raise mock_response
    if isinstance(mock_response, ModelResponseStream):
        yield mock_response
        return
    for i in range(0, len(mock_response), 3):
        completion_obj = Delta(role="assistant", content=mock_response[i : i + 3])
        if n is None:
            model_response.choices[0].delta = completion_obj
        else:
            _all_choices = []
            for j in range(n):
                _streaming_choice = litellm.utils.StreamingChoices(
                    index=j,
                    delta=litellm.utils.Delta(role="assistant", content=mock_response[i : i + 3]),
                )
                _all_choices.append(_streaming_choice)
            model_response.choices = _all_choices
        yield model_response
    if tool_calls_chunk is not None:
        yield tool_calls_chunk
    if prompt_tokens is not None:
        yield mock_stream_usage_chunk(model_response, model=model, prompt_tokens=prompt_tokens)


########## Reading Config File ############################
def read_config_args(config_path) -> object:
    try:
        import os

        os.getcwd()
        with open(config_path, "r") as config_file:
            config: Final = _OPAQUE_VALUE.validate_python(json.load(config_file))

        # read keys/ values from config file and return them
        return config
    except Exception as e:
        raise e


########## experimental completion variants ############################


def process_system_message(system_message: object, max_tokens: float, model: str | None):
    system_message_event: Final = {"role": "system", "content": system_message}
    system_message_tokens = get_token_count([system_message_event], model)

    if system_message_tokens > max_tokens:
        print_verbose("`tokentrimmer`: Warning, system message exceeds token limit. Trimming...")
        # shorten system message to fit within max_tokens
        new_system_message: Final = shorten_message_to_fit_limit(system_message_event, max_tokens, model)
        system_message_tokens = get_token_count([new_system_message], model)

    return system_message_event, max_tokens - system_message_tokens


def process_messages(messages, max_tokens: float, model: str | None):
    # Process messages from older to more recent
    messages = messages[::-1]
    final_messages = []
    verbose_logger.debug(
        "calling process_messages with messages: %s, max_tokens: %s, model: %s", messages, max_tokens, model
    )
    for message in messages:
        verbose_logger.debug("processing final_messages: %s", final_messages)
        used_tokens = get_token_count(final_messages, model)
        available_tokens = max_tokens - used_tokens
        verbose_logger.debug("used_tokens: %s, available_tokens: %s", used_tokens, available_tokens)
        if available_tokens <= 3:
            break

        final_messages = attempt_message_addition(
            final_messages=final_messages,
            message=message,
            available_tokens=available_tokens,
            max_tokens=max_tokens,
            model=model,
        )
        verbose_logger.debug("final_messages after attempt_message_addition: %s", final_messages)
    verbose_logger.debug("Final messages: %s", final_messages)
    return final_messages


def attempt_message_addition(
    final_messages, message: Mapping[str, object], available_tokens: float, max_tokens: float, model: str | None
):
    temp_messages: Final = [message] + final_messages
    temp_message_tokens: Final = get_token_count(messages=temp_messages, model=model)
    verbose_logger.debug("temp_message_tokens: %s, max_tokens: %s", temp_message_tokens, max_tokens)
    if temp_message_tokens <= max_tokens:
        return temp_messages

    # if temp_message_tokens > max_tokens, try shortening temp_messages
    elif "function_call" not in message:
        verbose_logger.debug("attempting to shorten message to fit limit")
        # fit updated_message to be within temp_message_tokens - max_tokens (aka the amount temp_message_tokens is greate than max_tokens)
        updated_message: Final = shorten_message_to_fit_limit(message, available_tokens, model)
        if (not final_messages and get_message_has_media()(message)) or can_add_message(
            updated_message, final_messages, max_tokens, model
        ):
            verbose_logger.debug("can add message, returning [updated_message] + final_messages")
            return [updated_message] + final_messages
        else:
            verbose_logger.debug("cannot add message, returning final_messages")
    return final_messages


def can_add_message(message, messages, max_tokens: float, model: str | None):
    if get_token_count(messages + [message], model) <= max_tokens:
        return True
    return False


def get_token_count(messages, model) -> int:
    return token_counter(model=model, messages=messages)


def _shorten_text(text: str, ratio: float) -> str:
    kept: Final = max(0, int(len(text) * ratio) - 1) // 2
    return text[:kept] + ".." + text[len(text) - kept :]


def _shorten_part(part: object, ratio: float) -> object:
    fields: Final = as_str_mapping(part)
    kind: Final = None if fields is None else fields.get("type")
    text: Final = fields.get(kind) if fields is not None and kind in ("text", "refusal") else None
    return {**fields, kind: _shorten_text(text, ratio)} if fields is not None and isinstance(text, str) else part


def _shorten_content(content: object, ratio: float) -> object:
    if isinstance(content, str):
        return _shorten_text(content, ratio)
    parts: Final = as_object_list(content)
    return content if parts is None else [_shorten_part(part, ratio) for part in parts]


def shorten_message_to_fit_limit(
    message, tokens_needed: float, model: str | None, raise_error_on_max_limit: bool = False
):
    """
    Shorten a message to fit within a token limit by removing characters from the middle.

    Args:
        message: The message to shorten
        tokens_needed: The maximum number of tokens allowed
        model: The model being used (optional)
        raise_error_on_max_limit: If True, raises an error when max attempts reached. If False, returns final trimmed content.
    """

    # For OpenAI models, even blank messages cost 7 token,
    # and if the buffer is less than 3, the while loop will never end,
    # hence the value 10.
    if model is not None and "gpt" in model and tokens_needed <= 10:
        return message

    content = message["content"]
    attempts = 0

    verbose_logger.debug("content: %s", content)

    while attempts < MAX_TOKEN_TRIMMING_ATTEMPTS:
        verbose_logger.debug("getting token count for message: %s", message)
        total_tokens = get_token_count([message], model)
        verbose_logger.debug("total_tokens: %s, tokens_needed: %s", total_tokens, tokens_needed)

        if total_tokens <= tokens_needed:
            break

        trimmed_content = _shorten_content(content, tokens_needed / total_tokens)
        if trimmed_content == content:
            break
        message["content"] = trimmed_content
        verbose_logger.debug("trimmed_content: %s", trimmed_content)
        content = trimmed_content
        attempts += 1

    if attempts >= MAX_TOKEN_TRIMMING_ATTEMPTS and raise_error_on_max_limit:
        raise Exception(
            f"Failed to trim message to fit within {tokens_needed} tokens after {MAX_TOKEN_TRIMMING_ATTEMPTS} attempts"
        )

    return message


# LiteLLM token trimmer
# this code is borrowed from https://github.com/KillianLucas/tokentrim/blob/main/tokentrim/tokentrim.py
# Credits for this code go to Killian Lucas
def _max_input_tokens_for_trimming(model: str | None) -> int | None:
    if model is None:
        return None
    if model in litellm.model_cost:
        return litellm.model_cost[model]["max_input_tokens"]
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider, separator, _ = model.partition("/")
    if not separator or (provider not in LlmProvidersSet and not JSONProviderRegistry.exists(provider)):
        return None
    model_info: Final = lookup_catalog_model_info(model, None)
    return None if isinstance(model_info, ModelInfoLookupMiss) else model_info.get("max_input_tokens")


def trim_messages(
    messages,
    model: str | None = None,
    trim_ratio: float = DEFAULT_TRIM_RATIO,
    return_response_tokens: bool = False,
    max_tokens: float | None = None,
):
    """
    Trim a list of messages to fit within a model's token limit.

    Args:
        messages: Input messages to be trimmed. Each message is a dictionary with 'role' and 'content'.
        model: The LiteLLM model being used (determines the token limit).
        trim_ratio: Target ratio of tokens to use after trimming. Default is 0.75, meaning it will trim messages so they use about 75% of the model's token limit.
        return_response_tokens: If True, also return the number of tokens left available for the response after trimming.
        max_tokens: Instead of specifying a model or trim_ratio, you can specify this directly.

    Returns:
        Trimmed messages and optionally the number of tokens available for response.
    """
    # Initialize max_tokens
    # if users pass in max tokens, trim to this amount
    original_messages: Final = messages
    messages = copy.deepcopy(messages)
    try:
        if max_tokens is None:
            max_tokens_for_model: Final = _max_input_tokens_for_trimming(model)
            if max_tokens_for_model is None:
                return messages
            max_tokens = int(max_tokens_for_model * trim_ratio)

        system_message = ""
        for message in messages:
            if message["role"] == "system":
                system_message += "\n" if system_message else ""
                system_message += message["content"]

        ## Handle Tool Call ## - check if last message is a tool response, return as is - https://github.com/BerriAI/litellm/issues/4931
        tool_messages: Final = []

        for message in reversed(messages):
            if message["role"] != "tool":
                break
            tool_messages.append(message)
        tool_messages.reverse()
        # # Remove the collected tool messages from the original list
        if len(tool_messages):
            messages = messages[: -len(tool_messages)]

        current_tokens: Final = token_counter(model=model or "", messages=messages)
        print_verbose(f"Current tokens: {current_tokens}, max tokens: {max_tokens}")

        # Do nothing if current tokens under messages
        if current_tokens < max_tokens:
            return messages + tool_messages

        #### Trimming messages if current_tokens > max_tokens
        print_verbose(
            f"Need to trim input messages: {messages}, current_tokens{current_tokens}, max_tokens: {max_tokens}"
        )
        system_message_event: dict | None = None
        if system_message:
            system_message_event, max_tokens = process_system_message(
                system_message=system_message, max_tokens=max_tokens, model=model
            )

            if max_tokens == 0:  # the system messages are too long
                return [system_message_event]

            # Since all system messages are combined and trimmed to fit the max_tokens,
            # we remove all system messages from the messages list
            messages = [message for message in messages if message["role"] != "system"]

        verbose_logger.debug("Processed system message: %s", system_message_event)
        final_messages = process_messages(messages=messages, max_tokens=max_tokens, model=model)
        verbose_logger.debug("Processed messages: %s", final_messages)

        # Add system message to the beginning of the final messages
        if system_message_event:
            final_messages = [system_message_event] + final_messages

        if len(tool_messages) > 0:
            final_messages.extend(tool_messages)

        verbose_logger.debug("Final messages: %s, return_response_tokens: %s", final_messages, return_response_tokens)
        if return_response_tokens:  # if user wants token count with new trimmed messages
            response_tokens: Final = max_tokens - get_token_count(final_messages, model)
            return final_messages, response_tokens
        return final_messages
    except Exception as e:  # [NON-Blocking, if error occurs just return final_messages
        verbose_logger.exception("Got exception while token trimming - %s", e)
        return original_messages


from litellm.caching.in_memory_cache import InMemoryCache


class AvailableModelsCache(InMemoryCache):
    def __init__(self, ttl_seconds: int = 300, max_size: int = 1000):
        super().__init__(ttl_seconds, max_size)
        self._env_hash: str | None = None

    def _get_env_hash(self) -> str:
        """Create a hash of relevant environment variables"""
        env_vars: Final = {k: v for k, v in os.environ.items() if k.startswith(("OPENAI", "ANTHROPIC", "AZURE", "AWS"))}
        return str(hash(frozenset(env_vars.items())))

    def _check_env_changed(self) -> bool:
        """Check if environment variables have changed"""
        current_hash: Final = self._get_env_hash()
        if self._env_hash is None:
            self._env_hash = current_hash
            return True
        return current_hash != self._env_hash

    def _get_cache_key(
        self,
        custom_llm_provider: str | None,
        litellm_params: LiteLLM_Params | None,
    ) -> str:
        valid_str = ""

        if litellm_params is not None:
            valid_str = litellm_params.model_dump_json()
        if custom_llm_provider is not None:
            valid_str = f"{custom_llm_provider}:{valid_str}"
        return hashlib.sha256(valid_str.encode()).hexdigest()

    def get_cached_model_info(
        self,
        custom_llm_provider: str | None = None,
        litellm_params: LiteLLM_Params | None = None,
    ) -> list[str] | None:
        """Get cached model info"""
        # Check if environment has changed
        if litellm_params is None and self._check_env_changed():
            self.cache_dict.clear()
            return None

        cache_key: Final = self._get_cache_key(custom_llm_provider, litellm_params)

        result: Final = self._cached(cache_key)

        if isinstance(result, Sequence):
            return list(result)
        if self._cached(_failed_listing_key(cache_key)) is not None:
            return []
        return None

    def set_cached_model_info(
        self,
        custom_llm_provider: str,
        litellm_params: LiteLLM_Params | None,
        available_models: list[str],
    ):
        """Set cached model info"""
        cache_key: Final = self._get_cache_key(custom_llm_provider, litellm_params)
        self._store(cache_key, copy.deepcopy(available_models))

    def set_failed_model_listing(
        self, custom_llm_provider: str, litellm_params: LiteLLM_Params | None, ttl_seconds: float
    ) -> None:
        cache_key: Final = self._get_cache_key(custom_llm_provider, litellm_params)
        self._store(_failed_listing_key(cache_key), True, ttl=ttl_seconds)

    def listing_lock(self, custom_llm_provider: str, litellm_params: LiteLLM_Params | None) -> threading.RLock:
        return _provider_listing_lock(self._get_cache_key(custom_llm_provider, litellm_params))

    def _cached(self, key: str) -> Sequence[str] | bool | None:
        return cast(Sequence[str] | bool | None, self.get_cache(key))

    def _store(self, key: str, value: object, ttl: float | None = None) -> None:
        self.set_cache(key, value, ttl=ttl)


def _failed_listing_key(cache_key: str) -> str:
    return f"{cache_key}:failed"


_PROVIDER_LISTING_LOCK_GUARD: Final = threading.Lock()


@lru_cache(maxsize=1024)
def _cached_provider_listing_lock(cache_key: str) -> threading.RLock:
    return threading.RLock()


def _provider_listing_lock(cache_key: str) -> threading.RLock:
    with _PROVIDER_LISTING_LOCK_GUARD:
        return _cached_provider_listing_lock(cache_key)


# Global cache instance
_model_cache: Final = AvailableModelsCache()

_FAILED_PROVIDER_LISTING_TTL_SECONDS: Final = 30


def _provider_api_key_env_vars(provider: str) -> tuple[str, ...]:
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    if provider == LlmProviders.TOGETHER_AI:
        return TOGETHER_AI_API_KEY_ENV_VARS
    json_provider: Final = JSONProviderRegistry.get(provider)
    derived: Final = (f"{provider.replace('_', '').upper()}_API_KEY", f"{provider.upper()}_API_KEY")
    return derived if json_provider is None else (*derived, *json_provider.api_key_envs)


def _infer_valid_provider_from_env_vars(
    custom_llm_provider: str | None = None,
) -> list[str]:
    environ_keys: Final = os.environ.keys()
    return [
        provider
        for provider in litellm.provider_list
        if (not custom_llm_provider or provider == custom_llm_provider)
        and any(name in environ_keys for name in _provider_api_key_env_vars(provider))
    ]


def _provider_listing_params(
    custom_llm_provider: str, litellm_params: LiteLLM_Params | None, configured_params: LiteLLM_Params | None = None
) -> Mapping[str, object] | None:
    if litellm_params is None:
        return None
    params: Final = litellm_params.model_dump(exclude_none=True)
    api_key: Final = litellm_params.api_key
    if not isinstance(api_key, AdminApiKeySecretReference):
        return params
    return {
        **params,
        "api_key": _secret_behind_api_key_reference(
            api_key,
            model=litellm_params.model,
            llm_provider=custom_llm_provider,
            upstream=params if configured_params is None else configured_params.model_dump(exclude_none=True),
        ),
    }


def _get_valid_models_from_provider_api(
    provider_config: BaseLLMModelInfo,
    custom_llm_provider: str,
    litellm_params: LiteLLM_Params | None = None,
    configured_params: LiteLLM_Params | None = None,
) -> list[str]:
    from litellm.llms.base_llm.auth.provider_oauth import OAuthTokenTimeout

    with _model_cache.listing_lock(custom_llm_provider, litellm_params):
        try:
            cached_result: Final = _model_cache.get_cached_model_info(custom_llm_provider, litellm_params)

            if cached_result is not None:
                return cached_result
            models: Final = provider_config.discover_models(
                litellm_params=_provider_listing_params(custom_llm_provider, litellm_params, configured_params)
            )

            _model_cache.set_cached_model_info(custom_llm_provider, litellm_params, models)
            return models
        except (httpx.TimeoutException, OAuthTokenTimeout) as e:
            verbose_logger.warning("Error getting valid models: %s", e)
            _model_cache.set_failed_model_listing(
                custom_llm_provider, litellm_params, ttl_seconds=_FAILED_PROVIDER_LISTING_TTL_SECONDS
            )
            return []
        except Exception as e:
            verbose_logger.warning("Error getting valid models: %s", e)
            return []


def _coreweave_models(provider: str, params: LiteLLM_Params) -> tuple[str, ...]:
    _, _, api_key, api_base = litellm.get_llm_provider(
        model=f"{provider}/*", api_key=params.api_key, api_base=params.api_base
    )
    if not api_key or not api_base or not api_base.strip():
        return bundled_provider_models(provider)

    listing_params: Final = params.model_copy(update={"api_key": api_key, "api_base": api_base})
    ids: Final = _get_valid_models_from_provider_api(
        litellm.WandbConfig(), provider, listing_params, configured_params=params
    )
    return tuple(f"{provider}/{model_id}" for model_id in ids)


def bundled_provider_models(provider: str) -> tuple[str, ...]:
    bundled: Final[tuple[str, ...]] = tuple(litellm.models_by_provider.get(provider, ()))
    cost_map: Final = _builtin_cost_map()
    return tuple(model for model in bundled if not is_hidden_as_retired(cost_map.get(model, {})))


AZURE_MODEL_PLACEHOLDER: Final = "Azure-LLM"


def resolve_check_provider_endpoint(
    check_provider_endpoint: bool | None,
    litellm_params: LiteLLM_Params | None,
) -> bool:
    if check_provider_endpoint is not None:
        return bool(check_provider_endpoint or litellm.check_provider_endpoint)
    deployment_setting: Final = getattr(litellm_params, "check_provider_endpoint", None)
    if isinstance(deployment_setting, bool):
        return deployment_setting
    return bool(litellm.check_provider_endpoint)


def get_valid_models(
    check_provider_endpoint: bool | None = None,
    custom_llm_provider: str | None = None,
    litellm_params: LiteLLM_Params | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
) -> list[str]:
    """
    Returns a list of valid LLMs based on the set environment variables

    Args:
        check_provider_endpoint: If True, will check the provider's endpoint for valid models.
        custom_llm_provider: If provided, will only check the provider's endpoint for valid models.
        api_key: If provided, will use the API key to get valid models.
        api_base: If provided, will use the API base to get valid models.
    Returns:
        A list of valid LLMs
    """

    try:
        ################################
        # init litellm_params
        #################################
        from litellm.types.router import LiteLLM_Params

        if litellm_params is None:
            litellm_params = LiteLLM_Params(model="")
        if api_key is not None:
            litellm_params.api_key = api_key
        if api_base is not None:
            litellm_params.api_base = api_base
        #################################

        resolved_check_provider_endpoint: Final = resolve_check_provider_endpoint(
            check_provider_endpoint, litellm_params
        )
        # get keys set in .env

        valid_providers: list[str] = []
        valid_models: Final[list[str]] = []
        # for all valid providers, make a list of supported llms

        if custom_llm_provider:
            valid_providers = [custom_llm_provider]
        else:
            valid_providers = _infer_valid_provider_from_env_vars(custom_llm_provider)

        for provider in valid_providers:
            provider_enum = LlmProviders(provider)
            provider_config = ProviderConfigManager.get_provider_model_info(model=None, provider=provider_enum)

            if custom_llm_provider and provider != custom_llm_provider:
                continue

            if provider == "azure":
                valid_models.append(AZURE_MODEL_PLACEHOLDER)
            elif resolved_check_provider_endpoint and provider in ("coreweave", "wandb"):
                valid_models.extend(_coreweave_models(provider_enum.value, litellm_params))
            elif provider_config is not None and resolved_check_provider_endpoint:
                valid_models.extend(
                    _get_valid_models_from_provider_api(
                        provider_config,
                        provider,
                        litellm_params,
                    )
                )
            else:
                valid_models.extend(bundled_provider_models(provider))

        return valid_models
    except Exception as e:
        verbose_logger.warning("Error getting valid models: %s", e)
        return []  # NON-Blocking


_MAX_INLINE_DEBUG_ARG_CHARS: Final = 500


def _debug_arg_repr(value: object) -> str:
    """Short form of a call argument, since the outgoing provider request log already prints the request body."""
    rendered: Final = repr(value)
    if len(rendered) <= _MAX_INLINE_DEBUG_ARG_CHARS:
        return rendered
    if isinstance(value, Sized):
        return f"<{type(value).__name__} len={len(value)}>"
    return f"<{type(value).__name__}>"


def _debug_params_repr(params: Mapping[str, object]) -> str:
    return "{" + ", ".join(f"{key!r}: {_debug_arg_repr(value)}" for key, value in params.items()) + "}"


def print_args_passed_to_litellm(
    original_function: Callable[..., object], args: Sequence[object], kwargs: Mapping[str, object]
):
    if not is_debugging_on():
        return
    try:
        # we've already printed this for acompletion, don't print for completion
        if (
            "acompletion" in kwargs
            and kwargs["acompletion"] is True
            and original_function.__name__ == "completion"
            or "aembedding" in kwargs
            and kwargs["aembedding"] is True
            and original_function.__name__ == "embedding"
            or (
                "aimg_generation" in kwargs
                and kwargs["aimg_generation"] is True
                and original_function.__name__ == "img_generation"
            )
        ):
            return

        args_str: Final = ", ".join(map(_debug_arg_repr, args))
        redacted_kwargs: Final = redact_credentials_in_payload(kwargs)
        kwargs_str: Final = ", ".join(f"{key}={_debug_arg_repr(value)}" for key, value in redacted_kwargs.items())
        print_verbose(
            "\n",
        )  # new line before
        print_verbose(
            "\033[92mRequest to litellm:\033[0m",
        )
        if args and kwargs:
            print_verbose(f"\033[92mlitellm.{original_function.__name__}({args_str}, {kwargs_str})\033[0m")
        elif args:
            print_verbose(f"\033[92mlitellm.{original_function.__name__}({args_str})\033[0m")
        elif kwargs:
            print_verbose(f"\033[92mlitellm.{original_function.__name__}({kwargs_str})\033[0m")
        else:
            print_verbose(f"\033[92mlitellm.{original_function.__name__}()\033[0m")
        print_verbose("\n")  # new line after
    except Exception:
        # This should always be non blocking
        pass


def get_logging_id(start_time, response_obj):
    try:
        response_id: Final = "time-" + start_time.strftime("%H-%M-%S-%f") + "_" + response_obj.get("id")
        return response_id
    except Exception:
        return None


def get_base_model_from_metadata(model_call_details: Mapping[str, object] | None = None) -> str | None:
    if model_call_details is None:
        return None
    litellm_params: Final = cast(Mapping[str, object], model_call_details.get("litellm_params", {}))
    if litellm_params is not None:
        base_model: Final = litellm_params.get("base_model", None)
        if isinstance(base_model, str):
            return base_model
        metadata: Final = cast(Mapping[str, object], litellm_params.get("metadata") or {})
        base_model_metadata_getter: Final[_BaseModelFromMetadataGetter] = (
            litellm_utils.get_base_model_from_litellm_call_metadata
        )
        base_model_from_metadata: Final = base_model_metadata_getter(metadata=metadata)
        if base_model_from_metadata is not None:
            return base_model_from_metadata

        litellm_metadata: Final = cast(Mapping[str, object], litellm_params.get("litellm_metadata", {}))
        litellm_metadata_getter: Final[_BaseModelFromMetadataGetter] = (
            litellm_utils.get_base_model_from_litellm_call_metadata
        )
        return litellm_metadata_getter(metadata=litellm_metadata)
    return None


_get_base_model_from_metadata = get_base_model_from_metadata


class ModelResponseIterator:
    def __init__(self, model_response: ModelResponse, convert_to_delta: bool = False):
        if convert_to_delta is True:
            _stream_response: Final = ModelResponseStream()
            _stream_response.choices[0].delta.content = model_response.choices[0].message.content
            _stream_response.choices[0].finish_reason = model_response.choices[0].finish_reason
            self.model_response: ModelResponse | ModelResponseStream = _stream_response
        else:
            self.model_response = model_response
        self.is_done = False

    # Sync iterator
    def __iter__(self):
        return self

    def __next__(self):
        if self.is_done:
            raise StopIteration
        self.is_done = True
        return self.model_response

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_done:
            raise StopAsyncIteration
        self.is_done = True
        return self.model_response


class ModelResponseListIterator:
    def __init__(self, model_responses: Sequence[object], delay: float | None = None):
        self.model_responses = model_responses
        self.index = 0
        self.delay = delay

    # Sync iterator
    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self.model_responses):
            raise StopIteration
        model_response: Final = self.model_responses[self.index]
        self.index += 1
        if self.delay:
            time.sleep(self.delay)
        return model_response

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index >= len(self.model_responses):
            raise StopAsyncIteration
        model_response: Final = self.model_responses[self.index]
        self.index += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return model_response


class CustomModelResponseIterator(Iterable):
    def __init__(self) -> None:
        super().__init__()


def is_cached_message(message: AllMessageValues) -> bool:
    """
    Returns true, if message is marked as needing to be cached.

    Used for anthropic/gemini context caching.

    Follows the anthropic format {"cache_control": {"type": "ephemeral"}}

    Can be disabled globally by setting litellm.disable_anthropic_gemini_context_caching_transform = True
    """
    # Check if context caching is disabled globally
    if litellm.disable_anthropic_gemini_context_caching_transform is True:
        return False

    # Check message-level cache_control (set by cache_control_injection_points hook for string content)
    message_level_cache_control: Final = message.get("cache_control")
    if (
        message_level_cache_control is not None
        and isinstance(message_level_cache_control, dict)
        and message_level_cache_control.get("type") == "ephemeral"
    ):
        return True

    if "content" not in message:
        return False

    content: Final = message["content"]

    # Handle non-list content types (None, str, etc.)
    if not isinstance(content, list):
        return False

    for content_item in content:
        # Ensure content_item is a dictionary before accessing keys
        if not isinstance(content_item, dict):
            continue

        cache_control = content_item.get("cache_control")
        if (
            content_item.get("type") == "text"
            and cache_control is not None
            and isinstance(cache_control, dict)
            and cache_control.get("type") == "ephemeral"
        ):
            return True

    return False


def is_base64_encoded(s: str) -> bool:
    try:
        # Strip out the prefix if it exists
        if not s.startswith(
            "data:"
        ):  # require `data:` for base64 str, like openai. Prevents false positives like s='Dog'
            return False

        s = s.split(",")[1]

        # Try to decode the string
        decoded_bytes: Final = base64.b64decode(s, validate=True)

        # Check if the original string can be re-encoded to the same string
        return base64.b64encode(decoded_bytes).decode("utf-8") == s
    except Exception:
        return False


def get_base64_str(s: str) -> str:
    """
    s: b64str OR data:image/png;base64,b64str
    """
    if "," in s:
        return s.split(",")[1]
    return s


def has_tool_call_blocks(messages: list[AllMessageValues]) -> bool:
    """
    Returns true, if messages has tool call blocks.

    Used for anthropic/bedrock message validation.
    """
    for message in messages:
        if message.get("tool_calls") is not None:
            return True
    return False


def any_assistant_message_has_thinking_blocks(
    messages: list[AllMessageValues],
) -> bool:
    """
    Returns true if ANY assistant message has thinking_blocks.

    This is used to prevent dropping the thinking param when some messages
    in the conversation already contain thinking blocks. Dropping thinking
    when thinking blocks exist causes Anthropic error:
    "When thinking is disabled, an assistant message cannot contain thinking"

    Related issue: https://github.com/BerriAI/litellm/issues/18926
    """
    for message in messages:
        if message.get("role") == "assistant":
            thinking_blocks = message.get("thinking_blocks")
            if thinking_blocks is not None and (not hasattr(thinking_blocks, "__len__") or len(thinking_blocks) > 0):
                return True
    return False


def last_assistant_with_tool_calls_has_no_thinking_blocks(
    messages: list[AllMessageValues],
) -> bool:
    """
    Returns true if the last assistant message with tool_calls has no thinking_blocks.

    This is used to detect when thinking param should be dropped to avoid
    Anthropic error: "Expected thinking or redacted_thinking, but found tool_use"

    When thinking is enabled, assistant messages with tool_calls must include thinking_blocks.
    If the client didn't preserve thinking_blocks, we need to drop the thinking param.

    IMPORTANT: This should only be used in conjunction with
    any_assistant_message_has_thinking_blocks() to ensure we don't drop thinking
    when other messages in the conversation contain thinking blocks.

    Related issues: https://github.com/BerriAI/litellm/issues/14194, https://github.com/BerriAI/litellm/issues/9020
    """
    # Find the last assistant message with tool_calls
    last_assistant_with_tools = None
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls") is not None:
            last_assistant_with_tools = message

    if last_assistant_with_tools is None:
        return False

    # Check if it has thinking_blocks
    thinking_blocks: Final = last_assistant_with_tools.get("thinking_blocks")
    return thinking_blocks is None or (hasattr(thinking_blocks, "__len__") and len(thinking_blocks) == 0)


def thinking_param_needs_replayed_thinking_blocks(thinking: object) -> bool:
    match thinking:
        case None | {"type": "adaptive"} | {"type": "between_tools"} | {"type": "disabled"}:
            return False
        case _:
            return True


def add_dummy_tool(custom_llm_provider: str) -> list[ChatCompletionToolParam]:
    """
    Prevent Anthropic from raising error when tool_use block exists but no tools are provided.

    Relevent Issues: https://github.com/BerriAI/litellm/issues/5388, https://github.com/BerriAI/litellm/issues/5747
    """
    return [
        ChatCompletionToolParam(
            type="function",
            function=ChatCompletionToolParamFunctionChunk(
                name="dummy_tool",
                description="This is a dummy tool call",  # provided to satisfy bedrock constraint.
                parameters={
                    "type": "object",
                    "properties": {},
                },
            ),
        )
    ]


from litellm.types.llms.openai import (
    ChatCompletionAudioObject,
    ChatCompletionImageObject,
    ChatCompletionTextObject,
    ChatCompletionUserMessage,
    OpenAIMessageContent,
    ValidUserMessageContentTypes,
)


def convert_to_dict(message: BaseModel | dict) -> dict[str, object]:
    """
    Converts a message to a dictionary if it's a Pydantic model.

    Args:
        message: The message, which may be a Pydantic model or a dictionary.

    Returns:
        dict: The converted message.
    """
    if isinstance(message, BaseModel):
        return message.model_dump(exclude_none=True)
    elif isinstance(message, dict):
        return message
    else:
        raise TypeError(f"Invalid message type: {type(message)}. Expected dict or Pydantic model.")


def convert_list_message_to_dict(
    messages: Sequence[BaseModel | Mapping[str, object]],
) -> list[dict[str, object]]:  # mutable-ok: callers mutate the returned message dicts
    def _as_message_value(message: BaseModel | Mapping[str, object]) -> AllMessageValues:
        return cast(  # cast-ok: message dicts satisfy the TypedDict shape
            AllMessageValues,
            convert_to_dict(
                cast("BaseModel | dict[str, object]", message)  # cast-ok: messages are dicts or pydantic models at runt
            ),
        )

    return [dict(cleanup_none_field_in_message(message=_as_message_value(message))) for message in messages]


_ASSISTANT_ONLY_MESSAGE_KEYS: Final = frozenset(
    {"tool_calls", "function_call", "reasoning_content", "reasoning_items", "thinking_blocks", "refusal", "audio"}
)


def validate_and_fix_openai_messages(
    messages: list, model: str = "", request_kwargs: Mapping[str, object] | None = None
):
    """
    Ensures all messages are valid OpenAI chat completion messages.

    Only an assistant turn carries the keys in _ASSISTANT_ONLY_MESSAGE_KEYS, so one sent without a role but with
    any of them, even set to null, gets "assistant" (issue #8661).
    """
    new_messages: Final = []
    for message in messages:
        if message.get("tool_calls"):
            message["tool_calls"] = jsonify_tools(tools=message["tool_calls"])

        convert_msg_to_dict = cast(  # cast-ok: message dicts satisfy the TypedDict shape
            AllMessageValues,
            convert_to_dict(
                cast("BaseModel | dict[str, object]", message)  # cast-ok: dicts or pydantic models at runtime
            ),
        )
        cleaned_message = cleanup_none_field_in_message(message=convert_msg_to_dict)
        if not cleaned_message.get("role") and not _ASSISTANT_ONLY_MESSAGE_KEYS.isdisjoint(convert_msg_to_dict):
            cleaned_message["role"] = "assistant"
        new_messages.append(cleaned_message)
    return validate_chat_completion_user_messages(messages=new_messages, model=model, request_kwargs=request_kwargs)


def validate_and_fix_openai_tools(tools: list | None) -> list[dict[str, object]] | None:
    """
    Ensure tools is List[dict] and not List[BaseModel]
    """
    new_tools: Final = []
    if tools is None:
        return tools
    for tool in tools:
        if isinstance(tool, BaseModel):
            new_tools.append(tool.model_dump())
        elif isinstance(tool, dict):
            new_tools.append(tool)
    return new_tools


def validate_and_fix_thinking_param(
    thinking: AnthropicThinkingParam | bool | None,
) -> AnthropicThinkingParam | Literal[False] | None:
    """
    Coerces thinking=True to enabled with the default medium budget, keeps thinking=False for
    completion() to resolve once the provider is known, and normalizes camelCase keys in the
    thinking param to snake_case. Handles clients that send budgetTokens instead of budget_tokens.
    """
    if thinking is True:
        return cast(
            "AnthropicThinkingParam",
            {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET},
        )
    if thinking is None or thinking is False or not isinstance(thinking, dict):
        return thinking
    normalized: Final = dict(thinking)
    if "budgetTokens" in normalized and "budget_tokens" not in normalized:
        normalized["budget_tokens"] = normalized.pop("budgetTokens")
    elif "budgetTokens" in normalized and "budget_tokens" in normalized:
        normalized.pop("budgetTokens")
    return cast("AnthropicThinkingParam", normalized)


def cleanup_none_field_in_message(message: AllMessageValues):
    """
    Cleans up the message by removing the none field.

    remove None fields in the message - e.g. {"function": None} - some providers raise validation errors
    """
    new_message: Final = message.copy()
    return {k: v for k, v in new_message.items() if v is not None}


def validate_chat_completion_user_messages(
    messages: list[AllMessageValues], model: str = "", request_kwargs: Mapping[str, object] | None = None
):
    """
    Ensures every message has a role and all user messages are valid OpenAI chat completion messages.

    Args:
        messages: List of message dictionaries
        model: Model named on the error raised for a malformed message
        request_kwargs: The request's provider settings, read to name the provider on that error

    Returns:
        List[dict]: The validated messages

    Raises:
        MissingMessageRoleError: If a message has no role
        MalformedRequestFieldError: If a user content part has an unknown type
    """
    for idx, m in enumerate(messages):
        if "role" not in m or not m["role"]:
            raise MissingMessageRoleError(
                message=f"Missing required parameter: 'messages[{idx}].role'.",
                model=model,
                llm_provider=_deployment_provider({**(request_kwargs or {}), "model": model}),
                body={
                    "type": "invalid_request_error",
                    "param": f"messages[{idx}].role",
                },
            )
        if m["role"] != "user":
            continue
        user_content = m.get("content")
        if not isinstance(user_content, list):
            continue
        for part_idx, item in enumerate(user_content):
            if not isinstance(item, dict) or item.get("type") in ValidUserMessageContentTypes:
                continue
            field = f"messages[{idx}].content[{part_idx}].type"
            raise MalformedRequestFieldError(
                message=(
                    f"Invalid user message at index {idx}. Please ensure all user messages are valid OpenAI chat "
                    f"completion messages. Invalid value at '{field}': {item.get('type')!r}. Supported values are: "
                    f"{', '.join(repr(content_type) for content_type in ValidUserMessageContentTypes)}."
                ),
                model=model,
                llm_provider=_deployment_provider({**(request_kwargs or {}), "model": model}),
                body={"type": "invalid_request_error", "param": field},
            )

    return messages


def validate_chat_completion_tool_choice(
    tool_choice: dict | str | None,
    model: str = "",
    drop_params: bool = False,
) -> dict[str, object] | str | None:
    """
    Confirm the tool choice is passed in the OpenAI format.

    Prevents user errors like: https://github.com/BerriAI/litellm/issues/7483
    """
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice
    elif isinstance(tool_choice, dict):
        tool_choice_type = tool_choice.get("type")
        if tool_choice_type in ("auto", "none", "required") and "function" not in tool_choice:
            return tool_choice_type
        if tool_choice_type == "allowed_tools":
            allowed_tools: Final = parse_allowed_tools_tool_choice_or_refuse(
                cast(  # cast-ok: widening an untyped dict to object is always sound, the helper validates it with pydantic
                    object, tool_choice
                ),
                model,
                drop_params,
            )
            return None if allowed_tools is None else dict(chat_allowed_tools_tool_choice(allowed_tools))

        # Standard OpenAI format: {"type": "function", "function": {...}}
        forces_hosted_tool: Final[bool] = (
            isinstance(tool_choice_type, str) and tool_choice_type in HOSTED_TOOL_CHOICE_TYPES
        )
        if not forces_hosted_tool and (tool_choice_type is None or tool_choice.get("function") is None):
            raise BadRequestError(
                message=f"Invalid tool choice, tool_choice={tool_choice}. Please ensure tool_choice follows the OpenAI spec",
                model=model,
                llm_provider="",
            )
        return tool_choice
    raise BadRequestError(
        message=(
            f"Invalid tool choice, tool_choice={tool_choice}. Got={type(tool_choice)}. Expecting str, or dict. "
            "Please ensure tool_choice follows the OpenAI tool_choice spec"
        ),
        model=model,
        llm_provider="",
    )


def validate_openai_optional_params(stop: str | list[str] | None = None, **kwargs: object) -> str | list[str] | None:
    """
    Validates and fixes OpenAI optional parameters.

    Args:
        stop: Stop sequences (string or list of strings)
        **kwargs: Additional optional parameters

    Returns:
        Validated stop parameter (truncated to 4 elements if needed)
    """
    if stop is not None and isinstance(stop, list) and not litellm.disable_stop_sequence_limit:
        # Truncate to 4 elements if more are provided as openai only supports up to 4 stop sequences
        if len(stop) > 4:
            stop = stop[:4]

    return stop


@lru_cache(maxsize=1)
def get_bundled_model_cost_map() -> Mapping[str, Mapping[str, object]]:
    try:
        model_cost_path: Final = resources.files("litellm").joinpath("model_prices_and_context_window_backup.json")
        bundled_entries: Final = _OPAQUE_VALUE.validate_python(json.loads(model_cost_path.read_text()))
    except Exception:
        return {}
    else:
        return bundled_entries  # pyright: ignore[reportReturnType]  # main returns the parsed JSON unchecked


_get_bundled_model_cost_map = get_bundled_model_cost_map


def _get_model_cost_entry_for_provider_config(
    model: str,
    provider: LlmProviders,
) -> Mapping[str, object]:
    candidate_keys: Final = (model, f"{provider.value}/{model}")
    model_info: Mapping[str, object] | None
    for model_key in candidate_keys:
        model_info = litellm.model_cost.get(model_key)
        if model_info is not None:
            return model_info

    bundled_model_cost: Final = get_bundled_model_cost_map()
    for model_key in candidate_keys:
        model_info = bundled_model_cost.get(model_key)
        if model_info is not None:
            return model_info
    return {}


class ProviderConfigManager:
    # Dictionary mapping for O(1) provider lookup
    # Stores tuples of (factory_function, needs_model_parameter)
    # This is initialized lazily on first access to avoid circular imports
    _PROVIDER_CONFIG_MAP: dict[LlmProviders, tuple[Callable[..., BaseConfig], bool]] | None = None

    @staticmethod
    def _build_provider_config_map() -> dict[LlmProviders, tuple[Callable[..., BaseConfig], bool]]:
        """Build the provider-to-config mapping dictionary.

        Returns a dict mapping provider to (factory_function, needs_model_parameter).
        This avoids expensive inspect.signature() calls at runtime.
        """
        return {
            # Most common providers first for readability
            # Format: (factory_function, needs_model_parameter: bool)
            LlmProviders.OPENAI: (lambda: litellm.OpenAIGPTConfig(), False),
            LlmProviders.ANTHROPIC: (lambda: litellm.AnthropicConfig(), False),
            LlmProviders.ANTHROPIC_GOOGLE_CLOUD: (lambda: litellm.AnthropicGoogleCloudConfig(), False),
            # AZURE is handled as a special case in get_provider_chat_config()
            # so that base_model can be threaded through for model-type detection.
            LlmProviders.AZURE_AI: (
                lambda model: ProviderConfigManager._get_azure_ai_config(model),
                True,
            ),
            LlmProviders.VERTEX_AI: (
                lambda model: ProviderConfigManager._get_vertex_ai_config(model),
                True,
            ),
            LlmProviders.BEDROCK: (
                lambda model: ProviderConfigManager._get_bedrock_config(model),
                True,
            ),
            LlmProviders.COHERE: (
                lambda model: ProviderConfigManager._get_cohere_config(model),
                True,
            ),
            LlmProviders.COHERE_CHAT: (
                lambda model: ProviderConfigManager._get_cohere_config(model),
                True,
            ),
            # Simple provider mappings (no model parameter needed)
            LlmProviders.DEEPSEEK: (lambda: litellm.DeepSeekChatConfig(), False),
            LlmProviders.TENCENT: (lambda: litellm.TencentChatConfig(), False),
            LlmProviders.GROQ: (lambda: litellm.GroqChatConfig(), False),
            LlmProviders.BEDROCK_MANTLE: (ProviderConfigManager.get_bedrock_mantle_config, True),
            LlmProviders.A2A: (lambda: litellm.A2AConfig(), False),
            LlmProviders.BYTEZ: (lambda: litellm.BytezChatConfig(), False),
            LlmProviders.DATABRICKS: (lambda: litellm.DatabricksConfig(), False),
            LlmProviders.XAI: (lambda: litellm.XAIChatConfig(), False),
            LlmProviders.ZAI: (lambda: litellm.ZAIChatConfig(), False),
            LlmProviders.BIGMODEL: (ProviderConfigManager._get_bigmodel_chat_config, False),
            LlmProviders.OPENCODE: (ProviderConfigManager.get_opencode_config, True),
            LlmProviders.OPENCODE_GO: (ProviderConfigManager.get_opencode_go_config, True),
            LlmProviders.LAMBDA_AI: (lambda: litellm.LambdaAIChatConfig(), False),
            LlmProviders.INCEPTION: (lambda: litellm.InceptionChatConfig(), False),
            LlmProviders.LLAMA: (lambda: litellm.LlamaAPIConfig(), False),
            LlmProviders.TEXT_COMPLETION_OPENAI: (
                lambda: litellm.OpenAITextCompletionConfig(),
                False,
            ),
            LlmProviders.SNOWFLAKE: (lambda: litellm.SnowflakeConfig(), False),
            LlmProviders.CLARIFAI: (lambda: litellm.ClarifaiConfig(), False),
            LlmProviders.ANTHROPIC_TEXT: (lambda: litellm.AnthropicTextConfig(), False),
            LlmProviders.VERTEX_AI_BETA: (lambda: litellm.VertexGeminiConfig(), False),
            LlmProviders.CLOUDFLARE: (lambda: litellm.CloudflareChatConfig(), False),
            LlmProviders.SAGEMAKER_CHAT: (lambda: litellm.SagemakerChatConfig(), False),
            LlmProviders.SAGEMAKER_NOVA: (lambda: litellm.SagemakerNovaConfig(), False),
            LlmProviders.SAGEMAKER: (lambda: litellm.SagemakerConfig(), False),
            LlmProviders.FIREWORKS_AI: (lambda: litellm.FireworksAIConfig(), False),
            LlmProviders.FRIENDLIAI: (lambda: litellm.FriendliaiChatConfig(), False),
            LlmProviders.WATSONX: (lambda: litellm.IBMWatsonXChatConfig(), False),
            LlmProviders.WATSONX_TEXT: (lambda: litellm.IBMWatsonXAIConfig(), False),
            LlmProviders.EMPOWER: (lambda: litellm.EmpowerChatConfig(), False),
            LlmProviders.MINIMAX: (lambda: litellm.MinimaxChatConfig(), False),
            LlmProviders.GITHUB: (lambda: litellm.GithubChatConfig(), False),
            LlmProviders.COMPACTIFAI: (lambda: litellm.CompactifAIChatConfig(), False),
            LlmProviders.GITHUB_COPILOT: (lambda: litellm.GithubCopilotConfig(), False),
            LlmProviders.CHATGPT: (lambda: litellm.ChatGPTConfig(), False),
            LlmProviders.GIGACHAT: (lambda: litellm.GigaChatConfig(), False),
            LlmProviders.RAGFLOW: (lambda: litellm.RAGFlowConfig(), False),
            LlmProviders.CUSTOM: (lambda: litellm.OpenAILikeChatConfig(), False),
            LlmProviders.CUSTOM_OPENAI: (lambda: litellm.OpenAILikeChatConfig(), False),
            LlmProviders.OPENAI_LIKE: (lambda: litellm.OpenAILikeChatConfig(), False),
            LlmProviders.AIOHTTP_OPENAI: (
                lambda: litellm.AiohttpOpenAIChatConfig(),
                False,
            ),
            LlmProviders.HOSTED_VLLM: (lambda: litellm.HostedVLLMChatConfig(), False),
            LlmProviders.LLAMAFILE: (lambda: litellm.LlamafileChatConfig(), False),
            LlmProviders.LM_STUDIO: (lambda: litellm.LMStudioChatConfig(), False),
            LlmProviders.GALADRIEL: (lambda: litellm.GaladrielChatConfig(), False),
            LlmProviders.REPLICATE: (lambda: litellm.ReplicateConfig(), False),
            LlmProviders.HUGGINGFACE: (lambda: litellm.HuggingFaceChatConfig(), False),
            LlmProviders.TOGETHER_AI: (lambda: litellm.TogetherAIChatConfig(), False),
            LlmProviders.OPENROUTER: (lambda: litellm.OpenrouterConfig(), False),
            LlmProviders.NADIR: (lambda: litellm.NadirConfig(), False),
            LlmProviders.VERCEL_AI_GATEWAY: (
                lambda: litellm.VercelAIGatewayConfig(),
                False,
            ),
            LlmProviders.EDENAI: (litellm.EdenAIChatConfig, False),
            LlmProviders.FAL_AI: (litellm.FalAIChatConfig, False),
            LlmProviders.COMETAPI: (lambda: litellm.CometAPIConfig(), False),
            LlmProviders.DATAROBOT: (lambda: litellm.DataRobotConfig(), False),
            LlmProviders.GEMINI: (lambda: litellm.GoogleAIStudioGeminiConfig(), False),
            LlmProviders.AI21: (lambda: litellm.AI21ChatConfig(), False),
            LlmProviders.AI21_CHAT: (lambda: litellm.AI21ChatConfig(), False),
            LlmProviders.AZURE_TEXT: (lambda: litellm.AzureOpenAITextConfig(), False),
            LlmProviders.NLP_CLOUD: (lambda: litellm.NLPCloudConfig(), False),
            LlmProviders.OOBABOOGA: (lambda: litellm.OobaboogaConfig(), False),
            LlmProviders.OLLAMA_CHAT: (lambda: litellm.OllamaChatConfig(), False),
            LlmProviders.DEEPINFRA: (lambda: litellm.DeepInfraConfig(), False),
            LlmProviders.CLF_AI_GATEWAY: (lambda: litellm.ClfAiGatewayConfig(), False),
            LlmProviders.PERPLEXITY: (lambda: litellm.PerplexityChatConfig(), False),
            LlmProviders.MISTRAL: (lambda: litellm.MistralConfig(), False),
            LlmProviders.CODESTRAL: (lambda: litellm.MistralConfig(), False),
            LlmProviders.NVIDIA_NIM: (lambda: litellm.NvidiaNimConfig(), False),
            LlmProviders.CEREBRAS: (lambda: litellm.CerebrasConfig(), False),
            LlmProviders.BASETEN: (lambda: litellm.BasetenConfig(), False),
            LlmProviders.VOLCENGINE: (lambda: litellm.VolcEngineConfig(), False),
            LlmProviders.TEXT_COMPLETION_CODESTRAL: (
                lambda: litellm.CodestralTextCompletionConfig(),
                False,
            ),
            LlmProviders.TEXT_COMPLETION_INCEPTION: (
                lambda: litellm.InceptionTextCompletionConfig(),
                False,
            ),
            LlmProviders.SAMBANOVA: (lambda: litellm.SambanovaConfig(), False),
            LlmProviders.MARITALK: (lambda: litellm.MaritalkConfig(), False),
            LlmProviders.VLLM: (lambda: litellm.VLLMConfig(), False),
            LlmProviders.OLLAMA: (lambda: litellm.OllamaConfig(), False),
            LlmProviders.PREDIBASE: (lambda: litellm.PredibaseConfig(), False),
            LlmProviders.TRITON: (lambda: litellm.TritonConfig(), False),
            LlmProviders.PETALS: (lambda: litellm.PetalsConfig(), False),
            LlmProviders.SAP_GENERATIVE_AI_HUB: (
                lambda: litellm.GenAIHubOrchestrationConfig(),
                False,
            ),
            LlmProviders.FEATHERLESS_AI: (lambda: litellm.FeatherlessAIConfig(), False),
            LlmProviders.SCALEDOWN: (lambda: litellm.ScaleDownChatConfig(), False),
            LlmProviders.NOVITA: (lambda: litellm.NovitaConfig(), False),
            LlmProviders.NEBIUS: (lambda: litellm.NebiusConfig(), False),
            LlmProviders.WANDB: (lambda: litellm.WandbConfig(), False),
            LlmProviders.DASHSCOPE: (lambda: litellm.DashScopeChatConfig(), False),
            LlmProviders.QWENCLOUD: (lambda: litellm.QwenCloudChatConfig(), False),
            LlmProviders.QWEN_AI_PLATFORM: (
                lambda: litellm.QwenAIPlatformChatConfig(),
                False,
            ),
            LlmProviders.MODELSCOPE: (lambda: litellm.ModelScopeChatConfig(), False),
            LlmProviders.MOONSHOT: (lambda: litellm.MoonshotChatConfig(), False),
            LlmProviders.DOCKER_MODEL_RUNNER: (
                lambda: litellm.DockerModelRunnerChatConfig(),
                False,
            ),
            LlmProviders.V0: (lambda: litellm.V0ChatConfig(), False),
            LlmProviders.MORPH: (lambda: litellm.MorphChatConfig(), False),
            LlmProviders.LITELLM_PROXY: (
                lambda: litellm.LiteLLMProxyChatConfig(),
                False,
            ),
            LlmProviders.GRADIENT_AI: (lambda: litellm.GradientAIConfig(), False),
            LlmProviders.NSCALE: (lambda: litellm.NscaleConfig(), False),
            LlmProviders.HEROKU: (lambda: litellm.HerokuChatConfig(), False),
            LlmProviders.OCI: (lambda: litellm.OCIChatConfig(), False),
            LlmProviders.HYPERBOLIC: (lambda: litellm.HyperbolicChatConfig(), False),
            LlmProviders.OVHCLOUD: (lambda: litellm.OVHCloudChatConfig(), False),
            LlmProviders.AMAZON_NOVA: (lambda: litellm.AmazonNovaChatConfig(), False),
            LlmProviders.LANGGRAPH: (
                lambda: ProviderConfigManager._get_langgraph_config(),
                False,
            ),
            LlmProviders.MICROSOFT_365_COPILOT: (
                lambda: ProviderConfigManager._get_microsoft_365_copilot_config(),
                False,
            ),
            LlmProviders.SAIL: (ProviderConfigManager._get_sail_chat_config, False),
            LlmProviders.LANGFLOW: (
                lambda: ProviderConfigManager._get_langflow_config(),
                False,
            ),
            LlmProviders.DATABRICKS_AGENT: (
                lambda: ProviderConfigManager._get_databricks_agent_config(),
                False,
            ),
            LlmProviders.GDC: (
                lambda: litellm.GDCGeminiConfig(),
                False,
            ),
        }

    @staticmethod
    def _get_azure_config(model: str, base_model: str | None = None) -> BaseConfig:
        """Get Azure config based on model type.

        When *base_model* is provided (e.g. ``"azure/gpt-5.2"``), it is used
        for model-type detection instead of *model* (the deployment name).
        This allows non-standard deployment names like ``"azure/foo"`` to be
        routed through the correct config when the user specifies the true
        underlying model via ``base_model``.
        """
        detection_model: Final = base_model or model
        if litellm.AzureOpenAIO1Config().is_o_series_model(model=detection_model):
            return litellm.AzureOpenAIO1Config()
        if litellm.AzureOpenAIGPT5Config.is_model_gpt_5_model(model=detection_model):
            return litellm.AzureOpenAIGPT5Config()
        return litellm.AzureOpenAIConfig()

    @staticmethod
    def _get_azure_ai_config(model: str) -> BaseConfig:
        """Get Azure AI config based on model type."""
        from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo

        return AzureFoundryModelInfo.get_azure_ai_config_for_model(model)

    @staticmethod
    def _get_vertex_ai_config(model: str) -> BaseConfig:
        """Get Vertex AI config based on model type."""
        if "gemini" in model:
            return litellm.VertexGeminiConfig()
        elif "claude" in model:
            return litellm.VertexAIAnthropicConfig()
        elif "gpt-oss" in model:
            from litellm.llms.vertex_ai.vertex_ai_partner_models.gpt_oss.transformation import (
                VertexAIGPTOSSTransformation,
            )

            return VertexAIGPTOSSTransformation()
        elif model in litellm.vertex_mistral_models or "mistral" in model:
            if "codestral" in model:
                return litellm.CodestralTextCompletionConfig()
            return litellm.VertexAIMistralConfig()
        elif model in litellm.vertex_ai_ai21_models:
            return litellm.VertexAIAi21Config()
        else:
            return litellm.VertexAILlama3Config()

    @staticmethod
    def _get_bedrock_config(model: str) -> BaseConfig:
        """Get Bedrock config based on model."""
        from litellm.llms.bedrock.common_utils import get_bedrock_chat_config

        return get_bedrock_chat_config(model=model)

    @staticmethod
    def _get_bigmodel_chat_config() -> BaseConfig:
        from litellm.llms.bigmodel.chat.transformation import BigModelChatConfig

        return BigModelChatConfig()

    @staticmethod
    def get_opencode_config(model: str) -> BaseConfig:
        from litellm.llms.opencode.chat.transformation import opencode_chat_config

        return opencode_chat_config(model, "opencode")

    @staticmethod
    def get_opencode_go_config(model: str) -> BaseConfig:
        from litellm.llms.opencode.chat.transformation import go_chat_config

        return go_chat_config(model)

    @staticmethod
    def get_bedrock_mantle_config(model: str, model_info: Mapping[str, object] | None = None) -> BaseConfig:
        from litellm.llms.bedrock_mantle.chat.claude_transformation import bedrock_mantle_chat_config

        return bedrock_mantle_chat_config(model, model_info)

    _get_bedrock_mantle_config = get_bedrock_mantle_config

    @staticmethod
    def _get_cohere_config(model: str) -> BaseConfig:
        """Get Cohere config based on route."""
        CohereModelInfo: Final = litellm_utils.CohereModelInfo
        route: Final = CohereModelInfo.get_cohere_route(model)
        if route == "v2":
            return litellm.CohereV2ChatConfig()
        return litellm.CohereChatConfig()

    @staticmethod
    def _get_sail_chat_config() -> BaseConfig:
        from litellm.llms.sail.chat.transformation import SailChatConfig

        return SailChatConfig()

    @staticmethod
    def _get_langgraph_config() -> BaseConfig:
        """Get LangGraph config."""
        from litellm.llms.langgraph.chat.transformation import LangGraphConfig

        return LangGraphConfig()

    @staticmethod
    def _get_microsoft_365_copilot_config() -> BaseConfig:
        from litellm.llms.microsoft_365_copilot.chat.transformation import Microsoft365CopilotChatConfig

        return Microsoft365CopilotChatConfig()

    @staticmethod
    def _get_langflow_config() -> BaseConfig:
        """Get LangFlow config."""
        from litellm.llms.langflow.chat.transformation import LangFlowConfig

        return LangFlowConfig()

    @staticmethod
    def _get_databricks_agent_config() -> BaseConfig:
        from litellm.llms.databricks.agent.transformation import DatabricksAgentConfig

        return DatabricksAgentConfig()

    @staticmethod
    def get_provider_chat_config(
        model: str,
        provider: LlmProviders,
        base_model: str | None = None,
    ) -> BaseConfig | None:
        """
        Returns the provider config for a given provider.

        Uses O(1) dictionary lookup for fast provider resolution.
        Python classes take priority over JSON (they have custom overrides).

        For Azure, *base_model* (when set) drives model-type detection so that
        non-standard deployment names still route to the correct config.
        """
        # Handle OpenAI special cases (O-series and GPT-5 models)
        if provider == LlmProviders.OPENAI:
            from litellm.llms.openai.chat.gpt_transformation import (
                OpenAIGPTConfig,
                OpenAIUnknownModelConfig,
            )

            if litellm.openaiOSeriesConfig.is_model_o_series_model(model=model):
                return litellm.openaiOSeriesConfig
            if litellm.OpenAIGPT5Config.is_openai_gpt_5_model(model=model):
                return litellm.OpenAIGPT5Config()
            if not OpenAIGPTConfig.is_openai_catalog_model(model):
                return OpenAIUnknownModelConfig()

        # Handle Azure before the generic map so base_model can be threaded through
        if provider == LlmProviders.AZURE:
            return ProviderConfigManager._get_azure_config(model=model, base_model=base_model)

        # Initialize provider config map lazily (avoids circular imports)
        if ProviderConfigManager._PROVIDER_CONFIG_MAP is None:
            ProviderConfigManager._PROVIDER_CONFIG_MAP = ProviderConfigManager._build_provider_config_map()

        # O(1) dictionary lookup — Python classes first (custom overrides take priority)
        config_entry: Final = ProviderConfigManager._PROVIDER_CONFIG_MAP.get(provider)
        if config_entry is not None:
            config_factory, needs_model = config_entry
            if needs_model:
                return config_factory(model)
            else:
                return config_factory()

        # Fall back to JSON providers (generic OpenAI-compatible)
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        if JSONProviderRegistry.exists(provider.value):
            provider_config: Final = JSONProviderRegistry.get(provider.value)
            if provider_config is None:
                raise ValueError(f"Provider {provider.value} not found")
            return create_config_class(provider_config)()

        return None

    @staticmethod
    def get_provider_embedding_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseEmbeddingConfig | None:
        if (
            litellm.LlmProviders.VOYAGE == provider
            and litellm.VoyageContextualEmbeddingConfig.is_contextualized_embeddings(model)
        ):
            return litellm.VoyageContextualEmbeddingConfig()
        elif (
            litellm.LlmProviders.VOYAGE == provider
            and litellm.VoyageMultimodalEmbeddingConfig.is_multimodal_embeddings(model)
        ):
            return litellm.VoyageMultimodalEmbeddingConfig()
        elif litellm.LlmProviders.VOYAGE == provider:
            return litellm.VoyageEmbeddingConfig()
        elif litellm.LlmProviders.TRITON == provider:
            return litellm.TritonEmbeddingConfig()
        elif litellm.LlmProviders.WATSONX == provider:
            return litellm.IBMWatsonXEmbeddingConfig()
        elif litellm.LlmProviders.SAP_GENERATIVE_AI_HUB == provider:
            return litellm.GenAIHubEmbeddingConfig()
        elif litellm.LlmProviders.INFINITY == provider:
            return litellm.InfinityEmbeddingConfig()
        elif litellm.LlmProviders.SAMBANOVA == provider:
            return litellm.SambaNovaEmbeddingConfig()
        elif litellm.LlmProviders.OCI == provider:
            from litellm.llms.oci.embed.transformation import OCIEmbedConfig

            return OCIEmbedConfig()
        elif litellm.LlmProviders.COHERE == provider or litellm.LlmProviders.COHERE_CHAT == provider:
            from litellm.llms.cohere.embed.transformation import CohereEmbeddingConfig

            return CohereEmbeddingConfig()
        elif litellm.LlmProviders.JINA_AI == provider:
            from litellm.llms.jina_ai.embedding.transformation import (
                JinaAIEmbeddingConfig,
            )

            return JinaAIEmbeddingConfig()
        elif litellm.LlmProviders.VOLCENGINE == provider:
            from litellm.llms.volcengine.embedding.transformation import (
                VolcEngineEmbeddingConfig,
            )

            return VolcEngineEmbeddingConfig()
        elif provider in (
            litellm.LlmProviders.DASHSCOPE,
            litellm.LlmProviders.QWENCLOUD,
            litellm.LlmProviders.QWEN_AI_PLATFORM,
        ):
            from litellm.llms.dashscope.common_utils import (
                get_dashscope_family_embedding_config,
            )

            return get_dashscope_family_embedding_config(provider.value)
        elif litellm.LlmProviders.OVHCLOUD == provider:
            return litellm.OVHCloudEmbeddingConfig()
        elif litellm.LlmProviders.SNOWFLAKE == provider:
            return litellm.SnowflakeEmbeddingConfig()
        elif litellm.LlmProviders.COMETAPI == provider:
            return litellm.CometAPIEmbeddingConfig()
        elif litellm.LlmProviders.GITHUB_COPILOT == provider:
            return litellm.GithubCopilotEmbeddingConfig()
        elif litellm.LlmProviders.OPENROUTER == provider:
            from litellm.llms.openrouter.embedding.transformation import (
                OpenrouterEmbeddingConfig,
            )

            return OpenrouterEmbeddingConfig()
        elif litellm.LlmProviders.VERCEL_AI_GATEWAY == provider:
            from litellm.llms.vercel_ai_gateway.embedding.transformation import (
                VercelAIGatewayEmbeddingConfig,
            )

            return VercelAIGatewayEmbeddingConfig()
        elif litellm.LlmProviders.GIGACHAT == provider:
            return litellm.GigaChatEmbeddingConfig()
        elif litellm.LlmProviders.HOSTED_VLLM == provider:
            return litellm.HostedVLLMEmbeddingConfig()
        elif litellm.LlmProviders.SAGEMAKER == provider:
            from litellm.llms.sagemaker.embedding.transformation import (
                SagemakerEmbeddingConfig,
            )

            return SagemakerEmbeddingConfig.get_model_config(model)
        elif litellm.LlmProviders.PERPLEXITY == provider:
            return litellm.PerplexityEmbeddingConfig()
        elif litellm.LlmProviders.EDENAI == provider:
            return litellm.EdenAIEmbeddingConfig()
        elif provider in (litellm.LlmProviders.OPENCODE, litellm.LlmProviders.OPENCODE_GO):
            from litellm.llms.opencode.embeddings.transformation import (
                OpenCodeEmbeddingConfig,
                OpenCodeGoEmbeddingConfig,
            )

            return (
                OpenCodeGoEmbeddingConfig()
                if provider == litellm.LlmProviders.OPENCODE_GO
                else OpenCodeEmbeddingConfig()
            )
        return None

    @staticmethod
    def get_provider_rerank_config(
        model: str,
        provider: LlmProviders,
        api_base: str | None,
        present_version_params: list[str],
    ) -> BaseRerankConfig:
        if litellm.LlmProviders.COHERE == provider or litellm.LlmProviders.COHERE_CHAT == provider:
            return (
                litellm.CohereRerankConfig()
                if should_use_cohere_v1_client(api_base, present_version_params)
                else litellm.CohereRerankV2Config()
            )
        elif litellm.LlmProviders.AZURE_AI == provider:
            return litellm.AzureAIRerankConfig()
        elif litellm.LlmProviders.INFINITY == provider:
            return litellm.InfinityRerankConfig()
        elif provider in (litellm.LlmProviders.JINA_AI, litellm.LlmProviders.SCALEWAY):
            return (
                litellm.ScalewayRerankConfig()
                if provider == litellm.LlmProviders.SCALEWAY
                else litellm.JinaAIRerankConfig()
            )
        elif litellm.LlmProviders.HOSTED_VLLM == provider:
            return litellm.HostedVLLMRerankConfig()
        elif litellm.LlmProviders.HUGGINGFACE == provider:
            return litellm.HuggingFaceRerankConfig()
        elif litellm.LlmProviders.DEEPINFRA == provider:
            return litellm.DeepinfraRerankConfig()
        elif litellm.LlmProviders.NVIDIA_NIM == provider:
            from litellm.llms.nvidia_nim.rerank.common_utils import (
                get_nvidia_nim_rerank_config,
            )

            return get_nvidia_nim_rerank_config(model)
        elif litellm.LlmProviders.VERTEX_AI == provider:
            return ProviderConfigManager._get_vertex_ai_rerank_config_cached()
        elif litellm.LlmProviders.SAGEMAKER == provider:
            from litellm.llms.sagemaker.rerank.transformation import SagemakerRerankConfig

            return SagemakerRerankConfig()
        elif litellm.LlmProviders.FIREWORKS_AI == provider:
            return litellm.FireworksAIRerankConfig()
        elif litellm.LlmProviders.VOYAGE == provider:
            return litellm.VoyageRerankConfig()
        elif litellm.LlmProviders.WATSONX == provider:
            return litellm.IBMWatsonXRerankConfig()
        elif provider in (
            litellm.LlmProviders.DASHSCOPE,
            litellm.LlmProviders.QWENCLOUD,
            litellm.LlmProviders.QWEN_AI_PLATFORM,
        ):
            from litellm.llms.dashscope.common_utils import (
                get_dashscope_family_rerank_config,
            )

            return get_dashscope_family_rerank_config(provider.value)
        return litellm.CohereRerankConfig()

    @staticmethod
    @lru_cache(maxsize=1)
    def _get_vertex_ai_rerank_config_cached() -> BaseRerankConfig:
        return litellm.VertexAIRerankConfig()

    @staticmethod
    def get_provider_decisions_config(model: str, provider: LlmProviders) -> BaseDecisionsConfig | None:
        if provider in (
            LlmProviders.GEMINI,
            LlmProviders.PERPLEXITY,
            LlmProviders.OPENCODE,
            LlmProviders.OPENCODE_GO,
        ):
            return {
                LlmProviders.GEMINI: litellm.GeminiDecisionsConfig,
                LlmProviders.PERPLEXITY: litellm.PerplexityDecisionsConfig,
                LlmProviders.OPENCODE: litellm.OpenCodeDecisionsConfig,
                LlmProviders.OPENCODE_GO: litellm.OpenCodeGoDecisionsConfig,
            }[provider]()
        if provider == LlmProviders.TYPESAFE:
            return litellm.TypeSafeDecisionsConfig()
        if provider in (LlmProviders.NACE, LlmProviders.VERTEX_AI):
            return {
                LlmProviders.NACE: litellm.NaceDecisionsConfig,
                LlmProviders.VERTEX_AI: litellm.VertexAIDecisionsConfig.for_model,
            }[provider](model=model)
        if provider == LlmProviders.OPENROUTER:
            return litellm.OpenRouterDecisionsConfig()
        if provider == LlmProviders.FIREWORKS_AI:
            return litellm.FireworksAIDecisionsConfig()
        if provider == LlmProviders.CLOUDFLARE:
            return litellm.CloudflareDecisionsConfig()
        if provider == LlmProviders.STRANDS_DECIDER:
            return litellm.StrandsDeciderDecisionsConfig()
        if provider == LlmProviders.DATABRICKS:
            return litellm.DatabricksDecisionsConfig()
        if provider == LlmProviders.HOSTED_VLLM:
            return litellm.HostedVLLMDecisionsConfig()
        if provider == LlmProviders.LM_STUDIO:
            return litellm.LMStudioDecisionsConfig()
        if provider in (LlmProviders.OLLAMA, LlmProviders.OLLAMA_CHAT):
            return litellm.OllamaDecisionsConfig()
        if provider == LlmProviders.LAYA:
            return litellm.LayaDecisionsConfig()
        if provider == LlmProviders.BESPOKE:
            return litellm.BespokeDecisionsConfig()
        if provider in (
            LlmProviders.EEVO,
            LlmProviders.BIVIA,
            LlmProviders.EMPIRIOLABS,
            LlmProviders.OPENAI,
            LlmProviders.AZURE,
            LlmProviders.AZURE_AI,
            LlmProviders.EU_JEV,
            LlmProviders.PARALLEL_AI,
            LlmProviders.VERCEL_AI_GATEWAY,
            LlmProviders.LITELLM_PROXY,
        ):
            configs: Final = {
                LlmProviders.EEVO: litellm.EevoDecisionsConfig,
                LlmProviders.BIVIA: litellm.BiviaDecisionsConfig,
                LlmProviders.EMPIRIOLABS: litellm.EmpirioLabsDecisionsConfig,
                LlmProviders.OPENAI: litellm.OpenAIDecisionsConfig,
                LlmProviders.AZURE: litellm.AzureDecisionsConfig,
                LlmProviders.AZURE_AI: litellm.AzureAIDecisionsConfig,
                LlmProviders.EU_JEV: litellm.EuJevDecisionsConfig,
                LlmProviders.PARALLEL_AI: litellm.ParallelAIDecisionsConfig,
                LlmProviders.VERCEL_AI_GATEWAY: litellm.VercelAIGatewayDecisionsConfig,
                LlmProviders.LITELLM_PROXY: litellm.LiteLLMProxyDecisionsConfig,
            }
            return configs[provider]()
        return None

    @staticmethod
    def get_provider_extraction_config(model: str, provider: LlmProviders) -> BaseExtractionConfig | None:
        if provider == LlmProviders.CLOUDFLARE:
            return litellm.CloudflareExtractionConfig()
        return None

    @staticmethod
    def get_provider_anthropic_messages_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseAnthropicMessagesConfig | None:
        return ProviderConfigManager._get_provider_anthropic_messages_config_cached(model=model, provider=provider)

    @staticmethod
    @lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)
    def _get_provider_anthropic_messages_config_cached(
        model: str,
        provider: LlmProviders,
    ) -> BaseAnthropicMessagesConfig | None:
        if provider == LlmProviders.BIGMODEL:
            from litellm.llms.bigmodel.messages.transformation import BigModelMessagesConfig

            return BigModelMessagesConfig()
        if provider in (LlmProviders.OPENCODE, LlmProviders.OPENCODE_GO):
            from litellm.llms.opencode.common_utils import opencode_endpoint
            from litellm.llms.opencode.messages.transformation import (
                OpenCodeGoMessagesConfig,
                OpenCodeMessagesConfig,
            )

            if opencode_endpoint(model, provider.value) != "/v1/messages":
                return None
            return OpenCodeGoMessagesConfig() if provider == LlmProviders.OPENCODE_GO else OpenCodeMessagesConfig()
        model_lower: Final = model.lower()
        if litellm.LlmProviders.ANTHROPIC == provider:
            return litellm.AnthropicMessagesConfig()
        if litellm.LlmProviders.ANTHROPIC_GOOGLE_CLOUD == provider:
            return litellm.AnthropicGoogleCloudMessagesConfig()
        # The 'BEDROCK' provider corresponds to Amazon's implementation of Anthropic Claude v3.
        # This mapping ensures that the correct configuration is returned for BEDROCK.
        elif litellm.LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.common_utils import BedrockModelInfo

            return BedrockModelInfo.get_bedrock_provider_config_for_messages_api(model)
        elif litellm.LlmProviders.BEDROCK_MANTLE == provider:
            if "claude" in model_lower:
                from litellm.llms.bedrock_mantle.messages.transformation import (
                    BedrockMantleAnthropicMessagesConfig,
                )

                return BedrockMantleAnthropicMessagesConfig()
        elif litellm.LlmProviders.VERTEX_AI == provider:
            if "claude" in model_lower:
                from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation import (
                    VertexAIPartnerModelsAnthropicMessagesConfig,
                )

                return VertexAIPartnerModelsAnthropicMessagesConfig()
        elif litellm.LlmProviders.AZURE_AI == provider:
            if "claude" in model_lower:
                from litellm.llms.azure_ai.anthropic.messages_transformation import (
                    AzureAnthropicMessagesConfig,
                )

                return AzureAnthropicMessagesConfig()
        elif litellm.LlmProviders.DATABRICKS == provider:
            from litellm.llms.databricks.common_utils import DatabricksBase

            if DatabricksBase.serves_native_anthropic_messages(model):
                from litellm.llms.databricks.messages.transformation import (
                    DatabricksAnthropicMessagesConfig,
                )

                return DatabricksAnthropicMessagesConfig()
        elif litellm.LlmProviders.MINIMAX == provider:
            from litellm.llms.minimax.messages.transformation import (
                MinimaxMessagesConfig,
            )

            return MinimaxMessagesConfig()
        elif litellm.LlmProviders.DEEPSEEK == provider:
            from litellm.llms.deepseek.messages.transformation import (
                DeepSeekAnthropicMessagesConfig,
            )

            return DeepSeekAnthropicMessagesConfig()
        elif litellm.LlmProviders.TENCENT == provider:
            from litellm.llms.tencent.messages.transformation import (
                TencentAnthropicMessagesConfig,
            )

            return TencentAnthropicMessagesConfig()
        elif litellm.LlmProviders.DASHSCOPE == provider:
            from litellm.llms.dashscope.messages.transformation import (
                DashScopeAnthropicMessagesConfig,
            )

            return DashScopeAnthropicMessagesConfig()
        elif litellm.LlmProviders.GITHUB_COPILOT == provider:
            if "claude" in model_lower:
                from litellm.llms.github_copilot.messages.transformation import (
                    GithubCopilotAnthropicMessagesConfig,
                )

                return GithubCopilotAnthropicMessagesConfig()
        elif litellm.LlmProviders.EDENAI == provider:
            return litellm.EdenAIAnthropicMessagesConfig()

        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        json_provider: Final = JSONProviderRegistry.get(provider.value)
        if json_provider is not None and JSONProviderRegistry.serves_endpoint(provider.value, model, "/v1/messages"):
            from litellm.llms.openai_like.messages.transformation import (
                JSONProviderAnthropicMessagesConfig,
            )

            return JSONProviderAnthropicMessagesConfig(json_provider)
        return None

    @staticmethod
    def get_provider_audio_transcription_config(
        model: str,
        provider: LlmProviders,
        base_model: str | None = None,
    ) -> BaseAudioTranscriptionConfig | None:
        model_cost_entry: Final = _get_model_cost_entry_for_provider_config(
            model=model,
            provider=provider,
        )
        if (
            litellm.LlmProviders.AZURE == provider
            and model_cost_entry.get("audio_transcription_config") == "azure_speech"
        ):
            from litellm.llms.azure.audio_transcription.transformation import (
                AzureSpeechAudioTranscriptionConfig,
            )

            return AzureSpeechAudioTranscriptionConfig()
        elif litellm.LlmProviders.DEEPGRAM == provider:
            return litellm.DeepgramAudioTranscriptionConfig()
        elif litellm.LlmProviders.GNANI == provider:
            from litellm.llms.gnani.audio_transcription.transformation import GnaniAudioTranscriptionConfig

            return GnaniAudioTranscriptionConfig()
        elif litellm.LlmProviders.ELEVENLABS == provider:
            from litellm.llms.elevenlabs.audio_transcription.transformation import (
                ElevenLabsAudioTranscriptionConfig,
            )

            return ElevenLabsAudioTranscriptionConfig()
        elif litellm.LlmProviders.GRADIUM == provider:
            from litellm.llms.gradium.audio_transcription.transformation import GradiumAudioTranscriptionConfig

            return GradiumAudioTranscriptionConfig()
        elif litellm.LlmProviders.XAI == provider:
            from litellm.llms.xai.audio_transcription.transformation import XAIAudioTranscriptionConfig

            return XAIAudioTranscriptionConfig()
        elif provider == litellm.LlmProviders.OPENCODE:
            from litellm.llms.opencode.audio_transcription.transformation import (
                OpenCodeAudioTranscriptionConfig,
            )

            return OpenCodeAudioTranscriptionConfig()
        elif litellm.LlmProviders.OPENAI == provider:
            if "gpt-transcribe" in (model, base_model):
                from litellm.llms.openai.transcriptions.gpt_transformation import (
                    OpenAIGPTTranscribeAudioTranscriptionConfig,
                )

                return OpenAIGPTTranscribeAudioTranscriptionConfig()
            elif "gpt-4o" in model or (model.startswith("gpt-") and "transcribe" in model):
                return litellm.OpenAIGPTAudioTranscriptionConfig()
            else:
                return litellm.OpenAIWhisperAudioTranscriptionConfig()
        elif litellm.LlmProviders.HOSTED_VLLM == provider:
            from litellm.llms.hosted_vllm.transcriptions.transformation import (
                HostedVLLMAudioTranscriptionConfig,
            )

            return HostedVLLMAudioTranscriptionConfig()
        elif litellm.LlmProviders.WATSONX == provider:
            from litellm.llms.watsonx.audio_transcription.transformation import (
                IBMWatsonXAudioTranscriptionConfig,
            )

            return IBMWatsonXAudioTranscriptionConfig()
        elif litellm.LlmProviders.OVHCLOUD == provider:
            from litellm.llms.ovhcloud.audio_transcription.transformation import (
                OVHCloudAudioTranscriptionConfig,
            )

            return OVHCloudAudioTranscriptionConfig()
        elif litellm.LlmProviders.SCALEWAY == provider:
            from litellm.llms.scaleway.audio_transcription.transformation import (
                ScalewayAudioTranscriptionConfig,
            )

            return ScalewayAudioTranscriptionConfig()
        elif litellm.LlmProviders.MISTRAL == provider:
            from litellm.llms.mistral.audio_transcription.transformation import (
                MistralAudioTranscriptionConfig,
            )

            return MistralAudioTranscriptionConfig()
        elif litellm.LlmProviders.NVIDIA_RIVA == provider:
            from litellm.llms.nvidia_riva.audio_transcription.transformation import (
                NvidiaRivaAudioTranscriptionConfig,
            )

            return NvidiaRivaAudioTranscriptionConfig()
        elif litellm.LlmProviders.SONIOX == provider:
            from litellm.llms.soniox.audio_transcription.transformation import (
                SonioxAudioTranscriptionConfig,
            )

            return SonioxAudioTranscriptionConfig()
        elif litellm.LlmProviders.ZOOM_AI == provider:
            from litellm.llms.zoom_ai.audio_transcription.transformation import (
                ZoomAIAudioTranscriptionConfig,
            )

            return ZoomAIAudioTranscriptionConfig()
        elif litellm.LlmProviders.VERTEX_AI == provider:
            bare_vertex_model: Final = model.removeprefix("vertex_ai/")
            if bare_vertex_model.startswith("gemini") and "transcribe" in bare_vertex_model:
                from litellm.llms.vertex_ai.audio_transcription.gemini_transcribe_transformation import (
                    VertexGeminiAudioTranscriptionConfig,
                )

                return VertexGeminiAudioTranscriptionConfig()
            from litellm.llms.vertex_ai.audio_transcription.transformation import (
                VertexAIAudioTranscriptionConfig,
            )

            return VertexAIAudioTranscriptionConfig()
        elif litellm.LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.audio_transcription.transformation import (
                GeminiAudioTranscriptionConfig,
            )

            return GeminiAudioTranscriptionConfig()
        elif litellm.LlmProviders.EDENAI == provider:
            return litellm.EdenAIAudioTranscriptionConfig()
        return None

    @staticmethod
    def get_provider_responses_api_config(
        provider: LlmProviders | str,
        model: str | None = None,
        api_base: str | None = None,
    ) -> BaseResponsesAPIConfig | None:
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        # Resolve provider string for JSON lookup
        provider_str: Final = provider.value if isinstance(provider, LlmProviders) else str(provider)

        # Try to convert to enum for Python class lookup first.
        # Python classes take priority over JSON (they have custom overrides).
        provider_enum: LlmProviders | None = None
        if isinstance(provider, LlmProviders):
            provider_enum = provider
        else:
            try:
                provider_enum = LlmProviders(provider)
            except ValueError:
                pass

        # Check Python classes first (custom overrides take priority)
        result: Final = ProviderConfigManager._get_python_responses_api_config(provider_enum, model, api_base)
        if result is not None:
            return result

        # Fall back to JSON providers (generic OpenAI-compatible)
        if JSONProviderRegistry.serves_endpoint(provider_str, model, "/v1/responses"):
            provider_config: Final = JSONProviderRegistry.get(provider_str)
            if provider_config is not None:
                return create_responses_config_class(provider_config)()

        return None

    @staticmethod
    def _get_python_responses_api_config(
        provider: LlmProviders | None,
        model: str | None = None,
        api_base: str | None = None,
    ) -> BaseResponsesAPIConfig | None:
        """Check for Python-class-based responses API configs (custom overrides)."""
        if provider is None:
            return None

        if provider == LlmProviders.BIGMODEL:
            from litellm.llms.bigmodel.responses.transformation import BigModelResponsesAPIConfig

            return BigModelResponsesAPIConfig()
        if provider in (LlmProviders.OPENCODE, LlmProviders.OPENCODE_GO):
            from litellm.llms.opencode.common_utils import opencode_endpoint
            from litellm.llms.opencode.responses.transformation import (
                OpenCodeGoResponsesConfig,
                OpenCodeResponsesConfig,
            )

            if opencode_endpoint(model or "", provider.value) != "/v1/responses":
                return None
            return OpenCodeGoResponsesConfig() if provider == LlmProviders.OPENCODE_GO else OpenCodeResponsesConfig()
        if litellm.LlmProviders.OPENAI == provider:
            return litellm.OpenAIResponsesAPIConfig()
        elif litellm.LlmProviders.AZURE == provider:
            # Check if it's an O-series model
            # Note: GPT models (gpt-3.5, gpt-4, gpt-5, etc.) support temperature parameter
            # O-series models (o1, o3) do not contain "gpt" and have different parameter restrictions
            is_gpt_model: Final = model and "gpt" in model.lower()
            is_o_series = model and ("o_series" in model.lower() or (supports_reasoning(model) and not is_gpt_model))

            if is_o_series:
                return litellm.AzureOpenAIOSeriesResponsesAPIConfig()
            else:
                return litellm.AzureOpenAIResponsesAPIConfig()
        elif litellm.LlmProviders.AZURE_AI == provider:
            from litellm.llms.azure_ai.common_utils import (
                azure_ai_supports_native_responses,
                is_foundry_project_agent,
                is_foundry_v1_model_router,
            )
            from litellm.llms.azure_ai.responses.transformation import (
                AzureAIAgentResponsesAPIConfig,
            )

            if is_foundry_project_agent(model):
                return AzureAIAgentResponsesAPIConfig()
            if azure_ai_supports_native_responses(model, api_base) or is_foundry_v1_model_router(model, api_base):
                return litellm.AzureAIResponsesAPIConfig()
            return None
        elif litellm.LlmProviders.XAI == provider:
            return litellm.XAIResponsesAPIConfig()
        elif litellm.LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.responses.transformation import VertexAIMuseResponsesAPIConfig

            return VertexAIMuseResponsesAPIConfig.for_model(model)
        elif litellm.LlmProviders.SAIL == provider:
            from litellm.llms.sail.responses.transformation import SailResponsesAPIConfig

            return SailResponsesAPIConfig()
        elif litellm.LlmProviders.GITHUB_COPILOT == provider:
            from litellm.llms.github_copilot.responses.transformation import (
                github_copilot_supports_responses_api,
            )

            if model is None or github_copilot_supports_responses_api(model=model):
                return litellm.GithubCopilotResponsesAPIConfig()
            return None
        elif litellm.LlmProviders.CHATGPT == provider:
            return litellm.ChatGPTResponsesAPIConfig()
        elif litellm.LlmProviders.LITELLM_PROXY == provider:
            return litellm.LiteLLMProxyResponsesAPIConfig()
        elif litellm.LlmProviders.VOLCENGINE == provider:
            return litellm.VolcEngineResponsesAPIConfig()
        elif litellm.LlmProviders.MANUS == provider:
            return litellm.ManusResponsesAPIConfig()
        elif litellm.LlmProviders.PERPLEXITY == provider:
            return litellm.PerplexityResponsesConfig()
        elif litellm.LlmProviders.DATABRICKS == provider:
            # Databricks Responses API is only compatible with OpenAI GPT models
            if model and "gpt" in model.lower():
                return litellm.DatabricksResponsesAPIConfig()
            return None
        elif litellm.LlmProviders.OPENROUTER == provider:
            return litellm.OpenRouterResponsesAPIConfig()
        elif litellm.LlmProviders.HOSTED_VLLM == provider:
            return litellm.HostedVLLMResponsesAPIConfig()
        elif litellm.LlmProviders.FIREWORKS_AI == provider:
            return litellm.FireworksAIResponsesAPIConfig()
        elif litellm.LlmProviders.EDENAI == provider:
            return litellm.EdenAIResponsesAPIConfig()
        elif litellm.LlmProviders.BEDROCK == provider:
            # bedrock-runtime serves the OpenAI models on an OpenAI-compatible surface
            # (/openai/v1/responses) alongside Converse. The adapter decides whether a
            # given model is on it; None keeps the chat-completions bridge.
            if model is None:
                return litellm.BedrockOpenAIResponsesConfig()
            return litellm.BedrockOpenAIResponsesConfig.for_model(model)
        elif litellm.LlmProviders.BEDROCK_MANTLE == provider:
            # Capability and wire path are data-driven from the model's price-map
            # entry, with no model-name logic. Capability (can it serve Responses?) comes from
            # mantle_supports_responses (supported_endpoints / mode);
            # chat-only models (gpt-oss safeguard, nvidia, ...) return None and keep
            # the chat-completions emulation (responses/main.py "config is None").
            # The wire path comes from mantle_base_segment, which reads the
            # use_openai_responses_path flag: gpt-5.x and gemma-4-* on
            # /openai/v1/responses, everything else (incl. gpt-oss) on
            # /v1/responses.
            from litellm.llms.bedrock.common_utils import bedrock_model_encrypts_agent_messages
            from litellm.llms.bedrock_mantle.common_utils import (
                mantle_base_segment,
                mantle_supports_responses,
            )

            if not model or not mantle_supports_responses(model, litellm.model_cost):
                return None
            return litellm.BedrockMantleResponsesAPIConfig(
                use_openai_path=mantle_base_segment(model, litellm.model_cost) == "openai/v1",
                encrypted_agent_messages=bedrock_model_encrypts_agent_messages(model),
            )
        return None

    @staticmethod
    def get_provider_skills_api_config(
        provider: LlmProviders,
    ) -> BaseSkillsAPIConfig | None:
        """
        Get provider-specific Skills API configuration

        Args:
            provider: The LLM provider

        Returns:
            Provider-specific Skills API config or None
        """
        if litellm.LlmProviders.ANTHROPIC == provider:
            return litellm.AnthropicSkillsConfig()
        return None

    @staticmethod
    def get_provider_evals_api_config(
        provider: LlmProviders,
    ) -> BaseEvalsAPIConfig | None:
        """
        Get provider-specific Evals API configuration

        Args:
            provider: The LLM provider

        Returns:
            Provider-specific Evals API config or None
        """
        if litellm.LlmProviders.OPENAI == provider:
            from litellm.llms.openai.evals.transformation import OpenAIEvalsConfig

            return OpenAIEvalsConfig()
        return None

    @staticmethod
    def get_provider_text_completion_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseTextCompletionConfig:
        if LlmProviders.FIREWORKS_AI == provider:
            return litellm.FireworksAITextCompletionConfig()
        elif LlmProviders.TOGETHER_AI == provider:
            return litellm.TogetherAITextCompletionConfig()
        elif LlmProviders.TEXT_COMPLETION_INCEPTION == provider:
            return litellm.InceptionTextCompletionConfig()
        return litellm.OpenAITextCompletionConfig()

    @staticmethod
    def get_provider_token_counter(model: str, provider: LlmProviders) -> BaseTokenCounter | None:
        if provider == LlmProviders.ANTHROPIC_GOOGLE_CLOUD:
            from litellm.llms.anthropic_google_cloud.count_tokens import anthropic_google_cloud_token_counter

            return anthropic_google_cloud_token_counter()
        model_info: Final = ProviderConfigManager.get_provider_token_counter_model_info(model=model, provider=provider)
        return None if model_info is None else model_info.get_token_counter()

    @staticmethod
    def get_provider_model_info(  # noqa: C901  # provider dispatch table, one branch per provider
        model: str | None,
        provider: LlmProviders,
    ) -> BaseLLMModelInfo | None:
        if provider in (LlmProviders.OPENCODE, LlmProviders.OPENCODE_GO):
            from litellm.llms.opencode.chat.transformation import OpenCodeChatConfig, OpenCodeGoChatConfig

            return OpenCodeGoChatConfig() if provider == LlmProviders.OPENCODE_GO else OpenCodeChatConfig()
        if LlmProviders.FIREWORKS_AI == provider:
            return litellm.FireworksAIConfig()
        elif LlmProviders.BASETEN == provider:
            return litellm.BasetenConfig()
        elif LlmProviders.OPENAI == provider:
            return litellm.OpenAIGPTConfig()
        elif LlmProviders.GEMINI == provider:
            return litellm.GeminiModelInfo()
        elif LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.common_utils import VertexAIModelInfo

            return VertexAIModelInfo()
        elif LlmProviders.LITELLM_PROXY == provider:
            return litellm.LiteLLMProxyChatConfig()
        elif LlmProviders.TOPAZ == provider:
            return litellm.TopazModelInfo()
        elif LlmProviders.ANTHROPIC == provider:
            return litellm.AnthropicModelInfo()
        elif LlmProviders.XAI == provider:
            return litellm.XAIModelInfo()
        elif LlmProviders.MISTRAL == provider:
            from litellm.llms.mistral.chat.transformation import MistralConfig

            return MistralConfig()
        elif LlmProviders.OLLAMA == provider or LlmProviders.OLLAMA_CHAT == provider:
            # Dynamic model listing for Ollama server
            from litellm.llms.ollama.common_utils import OllamaModelInfo

            return OllamaModelInfo(custom_llm_provider=provider.value)
        elif LlmProviders.VLLM == provider:
            from litellm.llms.vllm.common_utils import VLLMModelInfo

            return VLLMModelInfo()
        elif LlmProviders.HOSTED_VLLM == provider:
            from litellm.llms.vllm.common_utils import HostedVLLMModelInfo

            return HostedVLLMModelInfo()
        elif LlmProviders.LEMONADE == provider:
            return litellm.LemonadeChatConfig()
        elif LlmProviders.CLARIFAI == provider:
            return litellm.ClarifaiConfig()
        elif LlmProviders.EDENAI == provider:
            return litellm.EdenAIChatConfig()
        elif LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.common_utils import BedrockModelInfo

            return BedrockModelInfo()
        elif LlmProviders.AZURE_AI == provider:
            from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo

            return AzureFoundryModelInfo(model=model)
        elif LlmProviders.DEEPSEEK == provider:
            from litellm.llms.deepseek.common_utils import DeepSeekModelInfo

            return DeepSeekModelInfo()
        elif LlmProviders.NEBIUS == provider:
            return litellm.NebiusConfig()
        elif LlmProviders.OPENROUTER == provider:
            from litellm.llms.openrouter.common_utils import OpenRouterModelInfo

            return OpenRouterModelInfo()
        return None

    @staticmethod
    def get_provider_token_counter_model_info(model: str, provider: LlmProviders) -> BaseLLMModelInfo | None:
        if provider == LlmProviders.BEDROCK_MANTLE:
            from litellm.llms.bedrock.common_utils import BedrockModelInfo
            from litellm.llms.bedrock_mantle.common_utils import is_mantle_claude_model

            return BedrockModelInfo() if is_mantle_claude_model(model) else None
        return ProviderConfigManager.get_provider_model_info(model=model, provider=provider)

    @staticmethod
    def get_provider_passthrough_config(
        model: str,
        provider: LlmProviders | str,
    ) -> BasePassthroughConfig | None:
        if LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.passthrough.transformation import (
                BedrockPassthroughConfig,
            )

            return BedrockPassthroughConfig()
        elif LlmProviders.BEDROCK_MANTLE == provider:
            from litellm.llms.bedrock_mantle.passthrough.transformation import (
                BedrockMantlePassthroughConfig,
            )

            return BedrockMantlePassthroughConfig()
        elif LlmProviders.VLLM == provider or LlmProviders.HOSTED_VLLM == provider:
            from litellm.llms.vllm.passthrough.transformation import (
                VLLMPassthroughConfig,
            )

            return VLLMPassthroughConfig()
        elif LlmProviders.AZURE == provider:
            from litellm.llms.azure.passthrough.transformation import (
                AzurePassthroughConfig,
            )

            return AzurePassthroughConfig()
        elif LlmProviders.AZURE_AI == provider:
            from litellm.llms.azure_ai.passthrough.transformation import (
                AzureAIPassthroughConfig,
            )

            return AzureAIPassthroughConfig()
        elif LlmProviders.GIGACHAT == provider:
            from litellm.llms.gigachat.passthrough.transformation import (
                GigaChatPassthroughConfig,
            )

            return GigaChatPassthroughConfig()
        elif LlmProviders.WATSONX == provider:
            from litellm.llms.watsonx.passthrough.transformation import (
                WatsonxPassthroughConfig,
            )

            return WatsonxPassthroughConfig()
        elif LlmProviders.NVIDIA_NIM == provider:
            from litellm.llms.nvidia_nim.passthrough.transformation import (
                NvidiaNimPassthroughConfig,
            )

            return NvidiaNimPassthroughConfig()
        return None

    @staticmethod
    def get_provider_image_variation_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseImageVariationConfig | None:
        if LlmProviders.OPENAI == provider:
            return litellm.OpenAIImageVariationConfig()
        elif LlmProviders.TOPAZ == provider:
            return litellm.TopazImageVariationConfig()
        return None

    @staticmethod
    def get_provider_files_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseFilesConfig | None:
        if LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.files.transformation import (
                GoogleAIStudioFilesHandler,  # experimental approach, to reduce bloat on __init__.py
            )

            return GoogleAIStudioFilesHandler()
        elif LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.files.transformation import VertexAIFilesConfig

            return VertexAIFilesConfig()
        elif LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

            return BedrockFilesConfig()
        elif LlmProviders.MANUS == provider:
            from litellm.llms.manus.files.transformation import ManusFilesConfig

            return ManusFilesConfig()
        elif LlmProviders.ANTHROPIC == provider:
            from litellm.llms.anthropic.files.transformation import AnthropicFilesConfig

            return AnthropicFilesConfig()
        elif LlmProviders.MISTRAL == provider:
            from litellm.llms.mistral.files.transformation import MistralFilesConfig

            return MistralFilesConfig()
        elif LlmProviders.XAI == provider:
            from litellm.llms.xai.files.transformation import XAIFilesConfig

            return XAIFilesConfig()
        return None

    @staticmethod
    def get_provider_batches_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseBatchesConfig | None:
        if LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.batches.transformation import BedrockBatchesConfig

            return BedrockBatchesConfig()
        elif LlmProviders.MISTRAL == provider:
            from litellm.llms.mistral.batches.transformation import MistralBatchesConfig

            return MistralBatchesConfig()
        elif LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.batches.transformation import GeminiBatchesConfig

            return GeminiBatchesConfig()
        return None

    @staticmethod
    def _get_vertex_ai_vector_stores_config(api_type: str | None) -> BaseVectorStoreConfig | None:
        if api_type == "rag_api" or api_type is None:
            from litellm.llms.vertex_ai.vector_stores.rag_api.transformation import (
                vertex_rag_api_vector_store_config,
            )

            return vertex_rag_api_vector_store_config
        if api_type == "search_api":
            from litellm.llms.vertex_ai.vector_stores.search_api.transformation import (
                vertex_search_api_vector_store_config,
            )

            return vertex_search_api_vector_store_config
        return None

    @staticmethod
    def get_provider_vector_stores_config(
        provider: LlmProviders,
        api_type: str | None = None,
    ) -> BaseVectorStoreConfig | None:
        """
        v2 vector store config, use this for new vector store integrations
        """
        if litellm.LlmProviders.OPENAI == provider:
            from litellm.llms.openai.vector_stores.transformation import (
                OpenAIVectorStoreConfig,
            )

            return OpenAIVectorStoreConfig()
        elif litellm.LlmProviders.AZURE == provider:
            from litellm.llms.azure.vector_stores.transformation import (
                AzureOpenAIVectorStoreConfig,
            )

            return AzureOpenAIVectorStoreConfig()
        elif litellm.LlmProviders.VERTEX_AI == provider:
            return ProviderConfigManager._get_vertex_ai_vector_stores_config(api_type)
        elif litellm.LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.vector_stores.transformation import (
                BedrockVectorStoreConfig,
            )

            return BedrockVectorStoreConfig()
        elif litellm.LlmProviders.PG_VECTOR == provider:
            from litellm.llms.pg_vector.vector_stores.transformation import (
                PGVectorStoreConfig,
            )

            return PGVectorStoreConfig()
        elif litellm.LlmProviders.AZURE_AI == provider:
            from litellm.llms.azure_ai.vector_stores.transformation import (
                AzureAIVectorStoreConfig,
            )

            return AzureAIVectorStoreConfig()
        elif litellm.LlmProviders.MILVUS == provider:
            from litellm.llms.milvus.vector_stores.transformation import (
                MilvusVectorStoreConfig,
            )

            return MilvusVectorStoreConfig()
        elif litellm.LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.vector_stores.transformation import (
                GeminiVectorStoreConfig,
            )

            return GeminiVectorStoreConfig()
        elif litellm.LlmProviders.RAGFLOW == provider:
            from litellm.llms.ragflow.vector_stores.transformation import (
                RAGFlowVectorStoreConfig,
            )

            return RAGFlowVectorStoreConfig()
        elif litellm.LlmProviders.S3_VECTORS == provider:
            from litellm.llms.s3_vectors.vector_stores.transformation import (
                S3VectorsVectorStoreConfig,
            )

            return S3VectorsVectorStoreConfig()
        elif litellm.LlmProviders.VALKEY == provider:
            from litellm.llms.valkey.vector_stores.transformation import (
                ValkeyVectorStoreConfig,
            )

            return ValkeyVectorStoreConfig()
        elif litellm.LlmProviders.MONGODB == provider:
            from litellm.llms.mongodb.vector_stores.transformation import (
                MongoDBVectorStoreConfig,
            )

            return MongoDBVectorStoreConfig()
        elif litellm.LlmProviders.OPENSEARCH == provider:
            from litellm.llms.opensearch.vector_stores.transformation import (
                OpenSearchVectorStoreConfig,
            )

            return OpenSearchVectorStoreConfig()
        return None

    @staticmethod
    def get_provider_vector_store_files_config(
        provider: LlmProviders,
    ) -> BaseVectorStoreFilesConfig | None:
        if litellm.LlmProviders.OPENAI == provider:
            from litellm.llms.openai.vector_store_files.transformation import (
                OpenAIVectorStoreFilesConfig,
            )

            return OpenAIVectorStoreFilesConfig()
        return None

    @staticmethod
    def get_provider_image_generation_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseImageGenerationConfig | None:
        if LlmProviders.OPENAI == provider:
            from litellm.llms.openai.image_generation import GPTImageGenerationConfig

            return GPTImageGenerationConfig()
        elif LlmProviders.AZURE == provider:
            from litellm.llms.azure.image_generation import (
                get_azure_image_generation_config,
            )

            return get_azure_image_generation_config(model)
        elif LlmProviders.AZURE_AI == provider:
            from litellm.llms.azure_ai.image_generation import (
                get_azure_ai_image_generation_config,
            )

            return get_azure_ai_image_generation_config(model)
        elif LlmProviders.XINFERENCE == provider:
            from litellm.llms.xinference.image_generation import (
                get_xinference_image_generation_config,
            )

            return get_xinference_image_generation_config(model)
        elif LlmProviders.RECRAFT == provider:
            from litellm.llms.recraft.image_generation import (
                get_recraft_image_generation_config,
            )

            return get_recraft_image_generation_config(model)
        elif LlmProviders.AIML == provider:
            from litellm.llms.aiml.image_generation import (
                get_aiml_image_generation_config,
            )

            return get_aiml_image_generation_config(model)
        elif LlmProviders.COMETAPI == provider:
            from litellm.llms.cometapi.image_generation import (
                get_cometapi_image_generation_config,
            )

            return get_cometapi_image_generation_config(model)
        elif LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.image_generation import (
                get_gemini_image_generation_config,
            )

            return get_gemini_image_generation_config(model)
        elif LlmProviders.LITELLM_PROXY == provider:
            from litellm.llms.litellm_proxy.image_generation.transformation import (
                LiteLLMProxyImageGenerationConfig,
            )

            return LiteLLMProxyImageGenerationConfig()
        elif LlmProviders.FAL_AI == provider:
            from litellm.llms.fal_ai.image_generation import (
                get_fal_ai_image_generation_config,
            )

            return get_fal_ai_image_generation_config(model)
        elif LlmProviders.REPLICATE == provider:
            from litellm.llms.replicate.image_generation.transformation import ReplicateImageGenerationConfig

            return ReplicateImageGenerationConfig()
        elif LlmProviders.STABILITY == provider:
            from litellm.llms.stability.image_generation import (
                get_stability_image_generation_config,
            )

            return get_stability_image_generation_config(model)
        elif LlmProviders.RUNWAYML == provider:
            from litellm.llms.runwayml.image_generation import (
                get_runwayml_image_generation_config,
            )

            return get_runwayml_image_generation_config(model)
        elif LlmProviders.BLACK_FOREST_LABS == provider:
            from litellm.llms.black_forest_labs.image_generation import (
                get_black_forest_labs_image_generation_config,
            )

            return get_black_forest_labs_image_generation_config(model)
        elif LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.image_generation import (
                get_vertex_ai_image_generation_config,
            )

            return get_vertex_ai_image_generation_config(model)
        elif LlmProviders.OPENROUTER == provider:
            from litellm.llms.openrouter.image_generation import (
                get_openrouter_image_generation_config,
            )

            return get_openrouter_image_generation_config(model)
        elif provider in (
            LlmProviders.DASHSCOPE,
            LlmProviders.QWENCLOUD,
            LlmProviders.QWEN_AI_PLATFORM,
        ):
            from litellm.llms.dashscope.common_utils import (
                get_dashscope_family_image_generation_config,
            )

            return get_dashscope_family_image_generation_config(provider.value)
        elif LlmProviders.MODELSCOPE == provider:
            from litellm.llms.modelscope.image_generation import (
                get_modelscope_image_generation_config,
            )

            return get_modelscope_image_generation_config(model)
        elif LlmProviders.EDENAI == provider:
            return litellm.EdenAIImageGenerationConfig()
        elif LlmProviders.TENCENT == provider:
            from litellm.llms.tencent.image_generation.transformation import (
                TencentImageGenerationConfig,
                is_tokenhub_image_model,
            )

            return TencentImageGenerationConfig() if is_tokenhub_image_model(model) else None
        elif LlmProviders.MINIMAX == provider:
            from litellm.llms.minimax.image_generation import MinimaxImageGenerationConfig

            return MinimaxImageGenerationConfig()
        elif LlmProviders.VOLCENGINE == provider:
            from litellm.llms.volcengine.image_generation import (
                VolcEngineImageGenerationConfig,
            )

            return VolcEngineImageGenerationConfig()
        elif LlmProviders.CLOUDFLARE == provider:
            from litellm.llms.cloudflare.image_generation import CloudflareImageGenerationConfig

            return CloudflareImageGenerationConfig()
        return None

    @staticmethod
    def get_provider_video_config(
        model: str | None,
        provider: LlmProviders | str,
    ) -> BaseVideoConfig | None:
        if not isinstance(provider, LlmProviders):
            custom_video_config: Final = ProviderConfigManager.get_custom_provider_video_config(provider)
            if custom_video_config is not None or provider not in LlmProvidersSet:
                return custom_video_config
            return ProviderConfigManager.get_provider_video_config(model=model, provider=LlmProviders(provider))
        if LlmProviders.OPENAI == provider:
            from litellm.llms.openai.videos.transformation import OpenAIVideoConfig

            return OpenAIVideoConfig()
        elif LlmProviders.AZURE == provider:
            from litellm.llms.azure.videos.transformation import AzureVideoConfig

            return AzureVideoConfig()
        elif LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.videos.transformation import GeminiVideoConfig

            return GeminiVideoConfig()
        elif LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.videos.transformation import VertexAIVideoConfig

            return VertexAIVideoConfig()
        elif provider in (
            LlmProviders.DASHSCOPE,
            LlmProviders.QWENCLOUD,
            LlmProviders.QWEN_AI_PLATFORM,
        ):
            from litellm.llms.dashscope.common_utils import (
                get_dashscope_family_video_config,
            )

            return get_dashscope_family_video_config(provider.value)
        elif LlmProviders.RUNWAYML == provider:
            from litellm.llms.runwayml.videos.transformation import RunwayMLVideoConfig

            return RunwayMLVideoConfig()
        elif LlmProviders.FAL_AI == provider:
            from litellm.llms.fal_ai.videos.transformation import FalAIVideoConfig

            return FalAIVideoConfig()
        elif LlmProviders.REPLICATE == provider:
            from litellm.llms.replicate.videos.transformation import ReplicateVideoConfig

            return ReplicateVideoConfig()
        elif LlmProviders.HOSTED_VLLM == provider:
            from litellm.llms.hosted_vllm.videos import get_hosted_vllm_video_config

            return get_hosted_vllm_video_config(model)
        elif LlmProviders.MINIMAX == provider:
            from litellm.llms.minimax.videos.transformation import MinimaxVideoConfig

            return MinimaxVideoConfig()
        elif LlmProviders.EDENAI == provider:
            return litellm.EdenAIVideoConfig()
        elif LlmProviders.VOLCENGINE == provider:
            from litellm.llms.volcengine.videos.transformation import VolcEngineVideoConfig

            return VolcEngineVideoConfig()
        return None

    @staticmethod
    def get_custom_llm_handler(provider: str | None) -> CustomLLM | None:
        """The `CustomLLM` registered for `provider` in `litellm.custom_provider_map`, if its handler is one."""
        from litellm.llms.custom_llm import CustomLLM

        return next(
            (
                item["custom_handler"]
                for item in litellm.custom_provider_map
                if item["provider"] == provider and isinstance(item["custom_handler"], CustomLLM)
            ),
            None,
        )

    @staticmethod
    def get_custom_provider_decisions_config(model: str, provider: str | None) -> BaseDecisionsConfig | None:
        """The Decisions config the `CustomLLM` registered for `provider` serves `model` with, if it has one."""
        handler: Final = ProviderConfigManager.get_custom_llm_handler(provider)
        return None if handler is None else handler.decisions_config(model)

    @staticmethod
    def get_custom_provider_video_config(provider: str) -> BaseVideoConfig | None:
        """The `BaseVideoConfig` registered for `provider` in `litellm.custom_provider_map`, if its handler is one."""
        from litellm.llms.base_llm.videos.transformation import BaseVideoConfig

        return next(
            (
                item["custom_handler"]
                for item in litellm.custom_provider_map
                if item["provider"] == provider and isinstance(item["custom_handler"], BaseVideoConfig)
            ),
            None,
        )

    @staticmethod
    def get_provider_container_config(
        provider: LlmProviders,
    ) -> BaseContainerConfig | None:
        if LlmProviders.OPENAI == provider:
            from litellm.llms.openai.containers.transformation import (
                OpenAIContainerConfig,
            )

            return OpenAIContainerConfig()
        if provider in (LlmProviders.AZURE, LlmProviders.AZURE_TEXT):
            from litellm.llms.azure.containers.transformation import (
                AzureContainerConfig,
            )

            return AzureContainerConfig()
        return None

    @staticmethod
    def get_provider_realtime_config(
        model: str,
        provider: LlmProviders,
        drop_params: bool = False,
        litellm_params: Mapping[str, object] = MappingProxyType({}),
    ) -> BaseRealtimeConfig | None:
        if LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.realtime.transformation import GeminiRealtimeConfig

            return GeminiRealtimeConfig(drop_params=drop_params)
        if LlmProviders.META == provider:
            from litellm.llms.meta.realtime.transformation import MetaRealtimeConfig

            return MetaRealtimeConfig(drop_params=drop_params)
        if LlmProviders.GNANI == provider:
            from litellm.llms.gnani.common_utils import is_prisma_v25, supports_realtime
            from litellm.llms.gnani.realtime.transformation import GnaniRealtimeConfig

            if not supports_realtime(model):
                return None
            return GnaniRealtimeConfig(drop_params=drop_params, requires_explicit_language=is_prisma_v25(model))
        if LlmProviders.SONIOX == provider:
            from litellm.llms.soniox.realtime.transformation import SonioxRealtimeConfig

            return SonioxRealtimeConfig.from_litellm_params(litellm_params, drop_params=drop_params)
        if LlmProviders.ELEVENLABS == provider:
            from litellm.llms.elevenlabs.realtime.transformation import elevenlabs_realtime_config

            return elevenlabs_realtime_config(litellm_params, model=model, drop_params=drop_params)
        return None

    @staticmethod
    def get_provider_realtime_http_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseRealtimeHTTPConfig | None:
        """
        Return the HTTP transformation config for realtime HTTP endpoints
        (POST /realtime/client_secrets and POST /realtime/calls).
        """

        if LlmProviders.OPENAI == provider:
            from litellm.llms.openai.realtime.http_transformation import (
                OpenAIRealtimeHTTPConfig,
            )

            return OpenAIRealtimeHTTPConfig()
        if LlmProviders.AZURE == provider:
            from litellm.llms.azure.realtime.http_transformation import (
                AzureRealtimeHTTPConfig,
            )

            return AzureRealtimeHTTPConfig()
        return None

    @staticmethod
    def _get_model_independent_image_edit_config(provider: LlmProviders) -> BaseImageEditConfig | None:
        if LlmProviders.AZURE == provider:
            from litellm.llms.azure.image_edit.transformation import (
                AzureImageEditConfig,
            )

            return AzureImageEditConfig()
        elif LlmProviders.RECRAFT == provider:
            from litellm.llms.recraft.image_edit.transformation import (
                RecraftImageEditConfig,
            )

            return RecraftImageEditConfig()
        elif LlmProviders.BLACK_FOREST_LABS == provider:
            from litellm.llms.black_forest_labs.image_edit.transformation import (
                BlackForestLabsImageEditConfig,
            )

            return BlackForestLabsImageEditConfig()
        elif LlmProviders.LITELLM_PROXY == provider:
            from litellm.llms.litellm_proxy.image_edit.transformation import (
                LiteLLMProxyImageEditConfig,
            )

            return LiteLLMProxyImageEditConfig()
        elif provider in (
            LlmProviders.DASHSCOPE,
            LlmProviders.QWENCLOUD,
            LlmProviders.QWEN_AI_PLATFORM,
        ):
            from litellm.llms.dashscope.common_utils import (
                get_dashscope_family_image_edit_config,
            )

            return get_dashscope_family_image_edit_config(provider.value)
        elif LlmProviders.MINIMAX == provider:
            from litellm.llms.minimax.image_edit import MinimaxImageEditConfig

            return MinimaxImageEditConfig()
        elif LlmProviders.VOLCENGINE == provider:
            from litellm.llms.volcengine.image_edit.transformation import (
                VolcEngineImageEditConfig,
            )

            return VolcEngineImageEditConfig()
        return None

    @staticmethod
    def get_provider_image_edit_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseImageEditConfig | None:
        model_independent_config: Final = ProviderConfigManager._get_model_independent_image_edit_config(provider)
        if model_independent_config is not None:
            return model_independent_config
        if LlmProviders.OPENAI == provider:
            from litellm.llms.openai.image_edit import OpenAIImageEditConfig

            return OpenAIImageEditConfig()
        elif LlmProviders.HOSTED_VLLM == provider:
            from litellm.llms.hosted_vllm.image_edit import get_hosted_vllm_image_edit_config

            return get_hosted_vllm_image_edit_config(model=model)
        elif LlmProviders.FAL_AI == provider:
            from litellm.llms.fal_ai.image_edit import get_fal_ai_image_edit_config

            return get_fal_ai_image_edit_config(model)
        elif LlmProviders.AZURE_AI == provider:
            from litellm.llms.azure_ai.image_edit import get_azure_ai_image_edit_config

            return get_azure_ai_image_edit_config(model)
        elif LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.image_edit import get_gemini_image_edit_config

            return get_gemini_image_edit_config(model)
        elif LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.image_edit import (
                get_vertex_ai_image_edit_config,
            )

            return get_vertex_ai_image_edit_config(model)
        elif LlmProviders.STABILITY == provider:
            from litellm.llms.stability.image_edit import (
                get_stability_image_edit_config,
            )

            return get_stability_image_edit_config(model)
        elif LlmProviders.BEDROCK == provider:
            from litellm.llms.bedrock.image_edit.handler import BedrockImageEdit

            return BedrockImageEdit.get_config_class(model)()
        elif LlmProviders.OPENROUTER == provider:
            from litellm.llms.openrouter.image_edit import (
                get_openrouter_image_edit_config,
            )

            return get_openrouter_image_edit_config(model)
        elif LlmProviders.TENCENT == provider:
            from litellm.llms.tencent.image_edit.transformation import (
                TencentImageEditConfig,
            )
            from litellm.llms.tencent.image_generation.transformation import (
                is_tokenhub_image_model,
            )

            return TencentImageEditConfig() if is_tokenhub_image_model(model) else None
        return None

    @staticmethod
    def get_provider_search_config(
        provider: SearchProviders,
    ) -> BaseSearchConfig | None:
        """
        Get Search configuration for a given provider.
        """
        from litellm.llms.apiserpent.search.transformation import (
            APISerpentSearchConfig,
        )
        from litellm.llms.azure.search.transformation import BingGroundingSearchConfig
        from litellm.llms.bedrock.search.transformation import AgentCoreSearchConfig
        from litellm.llms.brave.search.transformation import BraveSearchConfig
        from litellm.llms.dataforseo.search.transformation import DataForSEOSearchConfig
        from litellm.llms.deepseek.search.transformation import DeepSeekSearchConfig
        from litellm.llms.duckduckgo.search.transformation import DuckDuckGoSearchConfig
        from litellm.llms.exa_ai.search.transformation import ExaAISearchConfig
        from litellm.llms.fastcrw.search.transformation import FastCRWSearchConfig
        from litellm.llms.firecrawl.search.transformation import FirecrawlSearchConfig
        from litellm.llms.google_pse.search.transformation import GooglePSESearchConfig
        from litellm.llms.linkup.search.transformation import LinkupSearchConfig
        from litellm.llms.litellm_proxy.search.transformation import LiteLLMProxySearchConfig
        from litellm.llms.nimble.search.transformation import NimbleSearchConfig
        from litellm.llms.parallel_ai.search.transformation import (
            ParallelAISearchConfig,
        )
        from litellm.llms.perplexity.search.transformation import PerplexitySearchConfig
        from litellm.llms.searchapi.search.transformation import SearchAPIConfig
        from litellm.llms.searxng.search.transformation import SearXNGSearchConfig
        from litellm.llms.seltz.search.transformation import SeltzSearchConfig
        from litellm.llms.serper.search.transformation import SerperSearchConfig
        from litellm.llms.tavily.search.transformation import TavilySearchConfig
        from litellm.llms.tinyfish.search.transformation import TinyfishSearchConfig
        from litellm.llms.webiq.search.transformation import WebIQSearchConfig
        from litellm.llms.xai.search.transformation import XAISearchConfig
        from litellm.llms.you_com.search.transformation import YouComSearchConfig

        PROVIDER_TO_CONFIG_MAP: Final = {
            SearchProviders.PERPLEXITY: PerplexitySearchConfig,
            SearchProviders.TAVILY: TavilySearchConfig,
            SearchProviders.PARALLEL_AI: ParallelAISearchConfig,
            SearchProviders.EXA_AI: ExaAISearchConfig,
            SearchProviders.BRAVE: BraveSearchConfig,
            SearchProviders.GOOGLE_PSE: GooglePSESearchConfig,
            SearchProviders.DATAFORSEO: DataForSEOSearchConfig,
            SearchProviders.FIRECRAWL: FirecrawlSearchConfig,
            SearchProviders.FASTCRW: FastCRWSearchConfig,
            SearchProviders.SEARXNG: SearXNGSearchConfig,
            SearchProviders.LINKUP: LinkupSearchConfig,
            SearchProviders.DUCKDUCKGO: DuckDuckGoSearchConfig,
            SearchProviders.SEARCHAPI: SearchAPIConfig,
            SearchProviders.SERPER: SerperSearchConfig,
            SearchProviders.SELTZ: SeltzSearchConfig,
            SearchProviders.YOU_COM: YouComSearchConfig,
            SearchProviders.APISERPENT: APISerpentSearchConfig,
            SearchProviders.TINYFISH: TinyfishSearchConfig,
            SearchProviders.AGENTCORE: AgentCoreSearchConfig,
            SearchProviders.NIMBLE: NimbleSearchConfig,
            SearchProviders.BING_GROUNDING: BingGroundingSearchConfig,
            SearchProviders.WEBIQ: WebIQSearchConfig,
            SearchProviders.DEEPSEEK: DeepSeekSearchConfig,
            SearchProviders.XAI: XAISearchConfig,
            SearchProviders.LITELLM_PROXY: LiteLLMProxySearchConfig,
        }
        config_class: Final = PROVIDER_TO_CONFIG_MAP.get(provider, None)
        if config_class is None:
            return None
        return config_class()

    @staticmethod
    def get_provider_sandbox_config(
        provider: SandboxProviders,
    ) -> BaseSandboxConfig | None:
        """
        Get sandbox (code execution) configuration for a given provider.
        """
        from litellm.llms.e2b.sandbox.transformation import E2BSandboxConfig
        from litellm.llms.opensandbox.sandbox.transformation import (
            OpenSandboxSandboxConfig,
        )

        if provider == SandboxProviders.E2B:
            return E2BSandboxConfig()
        if provider == SandboxProviders.OPENSANDBOX:
            return OpenSandboxSandboxConfig()
        return None

    @staticmethod
    def get_provider_harness_config(harness: Harness) -> BaseHarnessConfig | None:
        """
        Get the agent-harness configuration (Claude Code, Codex, OpenCode, Deep Agents, Tool Loop).
        """
        from litellm.harness.types import Harness as _Harness

        if harness == _Harness.CLAUDE_CODE:
            from litellm.llms.claude_code.harness.transformation import (
                ClaudeCodeHarnessConfig,
            )

            return ClaudeCodeHarnessConfig()
        if harness == _Harness.CODEX:
            from litellm.llms.codex.harness.transformation import CodexHarnessConfig

            return CodexHarnessConfig()
        if harness == _Harness.OPENCODE:
            from litellm.llms.opencode.harness.transformation import (
                OpenCodeHarnessConfig,
            )

            return OpenCodeHarnessConfig()
        if harness == _Harness.PI:
            from litellm.llms.pi.harness.transformation import PiHarnessConfig

            return PiHarnessConfig()
        if harness == _Harness.DEEPAGENTS:
            from litellm.llms.deepagents.harness.transformation import (
                DeepAgentsHarnessConfig,
            )

            return DeepAgentsHarnessConfig()
        if harness == _Harness.TOOL_LOOP:
            from litellm.llms.tool_loop.harness.transformation import ToolLoopHarnessConfig

            return ToolLoopHarnessConfig()
        return None

    @staticmethod
    def _get_vertex_ai_text_to_speech_config(model: str) -> BaseTextToSpeechConfig | None:
        if "gemini" in model:
            # Gemini TTS uses the speech_to_completion bridge, and Google Cloud TTS param
            # mapping would drop response_format before the bridge sees it (LIT-6501)
            return None
        from litellm.llms.vertex_ai.text_to_speech.transformation import (
            VertexAILyriaTextToSpeechConfig,
            VertexAITextToSpeechConfig,
        )

        if VertexAILyriaTextToSpeechConfig.is_lyria_model(model):
            return VertexAILyriaTextToSpeechConfig()
        return VertexAITextToSpeechConfig()

    @staticmethod
    def get_provider_text_to_speech_config(
        model: str,
        provider: LlmProviders,
    ) -> BaseTextToSpeechConfig | None:
        """
        Get text-to-speech configuration for a given provider.
        """
        from litellm.llms.base_llm.text_to_speech.transformation import (
            BaseTextToSpeechConfig,
        )

        if litellm.LlmProviders.AZURE == provider:
            # Only return Azure AVA config for Azure Speech Service models (speech/)
            # Azure OpenAI TTS models (azure/azure-tts) should not use this config
            if model.startswith("speech/"):
                from litellm.llms.azure.text_to_speech.transformation import (
                    AzureAVATextToSpeechConfig,
                )

                return AzureAVATextToSpeechConfig()
        elif litellm.LlmProviders.ELEVENLABS == provider:
            from litellm.llms.elevenlabs.text_to_speech.transformation import (
                ElevenLabsTextToSpeechConfig,
            )

            return ElevenLabsTextToSpeechConfig()
        elif litellm.LlmProviders.GNANI == provider:
            from litellm.llms.gnani.text_to_speech.transformation import GnaniTextToSpeechConfig

            return GnaniTextToSpeechConfig()
        elif litellm.LlmProviders.GRADIUM == provider:
            from litellm.llms.gradium.text_to_speech.transformation import (
                GradiumTextToSpeechConfig,
            )

            return GradiumTextToSpeechConfig()
        elif litellm.LlmProviders.RUNWAYML == provider:
            from litellm.llms.runwayml.text_to_speech.transformation import (
                RunwayMLTextToSpeechConfig,
            )

            return RunwayMLTextToSpeechConfig()
        elif litellm.LlmProviders.VERTEX_AI == provider:
            return ProviderConfigManager._get_vertex_ai_text_to_speech_config(model)
        elif litellm.LlmProviders.MINIMAX == provider:
            from litellm.llms.minimax.text_to_speech.transformation import (
                MinimaxTextToSpeechConfig,
            )

            return MinimaxTextToSpeechConfig()
        elif litellm.LlmProviders.MISTRAL == provider:
            from litellm.llms.mistral.audio_speech.transformation import (
                MistralTextToSpeechConfig,
            )

            return MistralTextToSpeechConfig()
        elif litellm.LlmProviders.REPLICATE == provider:
            from litellm.llms.replicate.text_to_speech.transformation import ReplicateTextToSpeechConfig

            return ReplicateTextToSpeechConfig()
        elif litellm.LlmProviders.AWS_POLLY == provider:
            from litellm.llms.aws_polly.text_to_speech.transformation import (
                AWSPollyTextToSpeechConfig,
            )

            return AWSPollyTextToSpeechConfig()
        elif litellm.LlmProviders.EDENAI == provider:
            return litellm.EdenAITextToSpeechConfig()
        elif litellm.LlmProviders.DASHSCOPE == provider:
            from litellm.llms.dashscope.text_to_speech.transformation import (
                DashScopeTextToSpeechConfig,
            )

            return DashScopeTextToSpeechConfig()
        elif provider in (litellm.LlmProviders.OPENROUTER, litellm.LlmProviders.OPENCODE):
            from litellm.llms.opencode.audio_speech.transformation import OpenCodeTextToSpeechConfig
            from litellm.llms.openrouter.text_to_speech.transformation import OpenRouterTextToSpeechConfig

            return {
                litellm.LlmProviders.OPENROUTER: OpenRouterTextToSpeechConfig,
                litellm.LlmProviders.OPENCODE: OpenCodeTextToSpeechConfig,
            }[provider]()
        return None

    @staticmethod
    def get_provider_google_genai_generate_content_config(
        model: str,
        provider: LlmProviders,
        litellm_params: Mapping[str, object] | None = None,
    ) -> BaseGoogleGenAIGenerateContentConfig | None:
        if litellm.LlmProviders.GEMINI == provider:
            from litellm.llms.gemini.google_genai.transformation import (
                GoogleGenAIConfig,
            )

            return GoogleGenAIConfig()
        elif litellm.LlmProviders.VERTEX_AI == provider:
            from litellm.llms.vertex_ai.common_utils import uses_vertex_gemini_api
            from litellm.llms.vertex_ai.google_genai.transformation import (
                VertexAIGoogleGenAIConfig,
            )

            if not uses_vertex_gemini_api(model, litellm_params):
                return None
            return VertexAIGoogleGenAIConfig()
        elif provider in (LlmProviders.OPENCODE, LlmProviders.OPENCODE_GO):
            from litellm.llms.opencode.common_utils import opencode_endpoint
            from litellm.llms.opencode.google_genai.transformation import (
                OpenCodeGoGoogleGenAIConfig,
                OpenCodeGoogleGenAIConfig,
            )

            if opencode_endpoint(model, provider.value) != "/v1beta/models":
                return None
            return (
                OpenCodeGoGoogleGenAIConfig() if provider == LlmProviders.OPENCODE_GO else OpenCodeGoogleGenAIConfig()
            )
        return None


def get_end_user_id_for_cost_tracking(
    litellm_params: Mapping[str, object],
    service_type: Literal["litellm_logging", "prometheus"] = "litellm_logging",
) -> str | None:
    """
    Used for enforcing `disable_end_user_cost_tracking` param.

    service_type: "litellm_logging" or "prometheus" - used to allow prometheus only disable cost tracking.
    """
    get_litellm_metadata_from_kwargs: Final = litellm_utils.get_litellm_metadata_from_kwargs
    _metadata: Final = cast(dict, get_litellm_metadata_from_kwargs(dict(litellm_params=litellm_params)))

    end_user_id: Final = cast(
        str | None,
        litellm_params.get("user_api_key_end_user_id") or _metadata.get("user_api_key_end_user_id"),
    )
    if litellm.disable_end_user_cost_tracking:
        return None

    #######################################
    # By default we don't track end_user on prometheus since we don't want to increase cardinality
    # by default litellm.enable_end_user_cost_tracking_prometheus_only is None, so we don't track end_user on prometheus
    #######################################
    if service_type == "prometheus":
        if litellm.enable_end_user_cost_tracking_prometheus_only is not True:
            return None
    return end_user_id


def should_use_cohere_v1_client(api_base: str | None, present_version_params: list[str]):
    if not api_base:
        return False
    uses_v1_params: Final = ("max_chunks_per_doc" in present_version_params) and (
        "max_tokens_per_doc" not in present_version_params
    )
    return api_base.endswith("/v1/rerank") or (uses_v1_params and not api_base.endswith("/v2/rerank"))


def get_prompt_cache_min_tokens(model: str) -> int:
    """
    Returns the smallest prefix `model` will actually cache.

    Resolution order is an explicitly configured `MINIMUM_PROMPT_CACHE_TOKEN_COUNT`, then the
    model's `prompt_cache_min_tokens` in the cost map, then the provider-agnostic default. The
    cost map is the source of truth because the real minimum is per-model and per-platform:
    Anthropic's ranges from 512 to 4096 and moves in both directions across releases, and the
    same model can differ by platform.

    Never raises. An unresolvable model falls back to the default rather than propagating, so a
    caller cannot mistake "no entry for this model" for "this prompt is not cacheable".
    """
    if MINIMUM_PROMPT_CACHE_TOKEN_COUNT_OVERRIDE is not None:
        return MINIMUM_PROMPT_CACHE_TOKEN_COUNT_OVERRIDE
    try:
        min_tokens: Final = get_model_info(model=model).get("prompt_cache_min_tokens")
    except Exception:
        return DEFAULT_MINIMUM_PROMPT_CACHE_TOKEN_COUNT
    if min_tokens is None:
        return DEFAULT_MINIMUM_PROMPT_CACHE_TOKEN_COUNT
    return min_tokens


def is_prompt_caching_valid_prompt(
    model: str,
    messages: list[AllMessageValues] | None,
    tools: list[ChatCompletionToolParam] | None = None,
    custom_llm_provider: str | None = None,
    min_token_count: int | None = None,
) -> bool:
    """
    Returns true if the prompt is valid for prompt caching.

    The minimum cacheable prefix is per-model, so it is resolved from `model` unless the caller
    passes `min_token_count`. Callers that only hold a model-group alias (the router's deployment
    checks) must resolve the threshold themselves and pass it, because an alias resolves to
    nothing here and would silently fall back to the default.

    OpenAI's minimum is a flat 1024 across models, which the default already covers.
    """
    try:
        if messages is None:
            return False
        if custom_llm_provider is not None and not model.startswith(custom_llm_provider):
            model = custom_llm_provider + "/" + model
        if min_token_count is None:
            min_token_count = get_prompt_cache_min_tokens(model=model)
        return get_messages_reach_token_count()(
            model=model,
            messages=messages,
            threshold=min_token_count,
            tools=tools,
            use_default_image_token_count=True,
        )
    except Exception as e:
        verbose_logger.error("Error in is_prompt_caching_valid_prompt: %s", e)
        return False


def extract_duration_from_srt_or_vtt(srt_or_vtt_content: str) -> float | None:
    """
    Extracts the total duration (in seconds) from SRT or VTT content.

    Args:
        srt_or_vtt_content (str): The content of an SRT or VTT file as a string.

    Returns:
        Optional[float]: The total duration in seconds, or None if no timestamps are found.
    """
    # Regular expression to match timestamps in the format "hh:mm:ss,ms" or "hh:mm:ss.ms"
    timestamp_pattern: Final = r"(\d{2}):(\d{2}):(\d{2})[.,](\d{3})"

    timestamps: Final = re.finditer(timestamp_pattern, srt_or_vtt_content)

    # Convert timestamps to seconds and find the max (end time)
    durations: Final = [
        int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3]) + int(match[4]) / 1000.0 for match in timestamps
    ]

    return max(durations) if durations else None


def add_path_to_api_base(api_base: str, ending_path: str) -> str:
    """
    Adds an ending path to an API base URL while preventing duplicate path segments.

    Args:
        api_base: Base URL string
        ending_path: Path to append to the base URL

    Returns:
        Modified URL string with proper path handling
    """
    original_url: Final = httpx.URL(api_base)
    base_url: Final = original_url.copy_with(params={})  # Removes query params
    base_path: Final = original_url.path.rstrip("/")
    end_path: Final = ending_path.lstrip("/")

    # Split paths into segments
    base_segments: Final = [s for s in base_path.split("/") if s]
    end_segments: Final = [s for s in end_path.split("/") if s]

    # Find overlapping segments from the end of base_path and start of ending_path
    final_segments = []
    for i in range(len(base_segments)):
        if base_segments[i:] == end_segments[: len(base_segments) - i]:
            final_segments = base_segments[:i] + end_segments
            break
    else:
        # No overlap found, just combine all segments
        final_segments = base_segments + end_segments

    # Construct the new path
    modified_path: Final = "/" + "/".join(final_segments)
    modified_url: Final = base_url.copy_with(path=modified_path)

    # Re-add the original query parameters
    return str(modified_url.copy_with(params=original_url.params))


_add_path_to_api_base = add_path_to_api_base


def get_standard_openai_params(params: Mapping[str, object]) -> dict[str, object]:
    return {k: v for k, v in params.items() if k in litellm.OPENAI_CHAT_COMPLETION_PARAMS and v is not None}


def get_non_default_completion_params(kwargs: Mapping[str, object]) -> dict[str, object]:
    return filter_out_litellm_params(kwargs, excluding=litellm.OPENAI_CHAT_COMPLETION_PARAMS)


def reasoning_effort_with_summary_alias(
    reasoning_effort: object, params: Mapping[str, object], accepts_summary: bool
) -> object:
    summary: Final = peek_reasoning_summary_aliases(params)
    if not accepts_summary or not isinstance(summary, str):
        return reasoning_effort
    match reasoning_effort:
        case str():
            return {"effort": reasoning_effort, "summary": summary}
        case {"summary": _}:
            return reasoning_effort
        case {"effort": str() as effort}:
            return {"effort": effort, "summary": summary}
        case _:
            return reasoning_effort


def strip_reasoning_summary_aliases_from_optional_params(
    optional_params: Mapping[str, object],
) -> tuple[dict[str, object], object | None]:
    """Copy optional_params; remove reasoningSummary aliases from top-level and extra_body."""
    op: Final = dict(optional_params)
    rs_val = op.pop("reasoningSummary", None)
    snake_rs_val: Final = op.pop("reasoning_summary", None)
    if rs_val is None:
        rs_val = snake_rs_val
    eb = op.get("extra_body")
    if isinstance(eb, dict):
        eb = dict(eb)
        eb_rs_val: Final = eb.pop("reasoningSummary", None)
        eb_snake_rs_val: Final = eb.pop("reasoning_summary", None)
        if rs_val is None:
            rs_val = eb_rs_val
            if rs_val is None:
                rs_val = eb_snake_rs_val
        if eb:
            op["extra_body"] = eb
        else:
            op.pop("extra_body", None)
    return op, rs_val


def get_non_default_transcription_params(kwargs: Mapping[str, object]) -> dict[str, object]:
    from litellm.constants import OPENAI_TRANSCRIPTION_PARAMS

    return filter_out_litellm_params(kwargs, excluding=OPENAI_TRANSCRIPTION_PARAMS)


def add_openai_metadata(
    metadata: Mapping[str, object] | None,
) -> dict[str, str] | None:
    """
    Add metadata to openai optional parameters, excluding hidden params.

    OpenAI 'metadata' only supports string values.

    Args:
        params (dict): Dictionary of API parameters
        metadata (dict, optional): Metadata to include in the request

    Returns:
        dict: Updated parameters dictionary with visible metadata only
    """
    if metadata is None:
        return None
    # Only include non-hidden parameters
    visible_metadata: dict[str, str] = {
        str(k): v
        for k, v in metadata.items()
        if k not in {"hidden_params", SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY} and isinstance(v, str)
    }

    # max 16 keys allowed by openai - trim down to 16
    if len(visible_metadata) > 16:
        filtered_metadata: Final = {}
        idx = 0
        for k, v in visible_metadata.items():
            if idx < 16:
                filtered_metadata[k] = v
            idx += 1
        visible_metadata = filtered_metadata

    return visible_metadata.copy()


def get_requester_metadata(metadata: Mapping[str, object]):
    if not metadata:
        return None

    requester_metadata: Final = metadata.get("requester_metadata")
    if isinstance(requester_metadata, dict):
        cleaned_metadata = add_openai_metadata(requester_metadata)
        if cleaned_metadata:
            return cleaned_metadata

    cleaned_metadata = add_openai_metadata(metadata)
    if cleaned_metadata:
        return cleaned_metadata

    return None


def return_raw_request(endpoint: CallTypes, kwargs: Mapping[str, object]) -> RawRequestTypedDict:
    """
    Return the json str of the request

    This is currently in BETA, and tested for `/chat/completions` -> `litellm.completion` calls.
    """
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging, RawRequestCaptured

    litellm_logging_obj: Final = Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        litellm_call_id="1234",
        start_time=datetime.now(),
        function_id="1234",
        log_raw_request_response=True,
        raw_request_only=True,
    )

    llm_api_endpoint: Final = _OPAQUE_VALUE.validate_python(getattr(litellm, endpoint.value))

    received_exception = ""

    try:
        callable_of(llm_api_endpoint)(
            **kwargs,
            litellm_logging_obj=litellm_logging_obj,
            api_key="my-fake-api-key",
        )
    except RawRequestCaptured:
        received_exception = (
            "raw request was not captured before the provider call; check the proxy logs for the pre_call error"
        )
    except Exception as e:
        received_exception = str(e)

    raw_request_typed_dict: Final = litellm_logging_obj.model_call_details.get("raw_request_typed_dict")
    if raw_request_typed_dict:
        return cast(RawRequestTypedDict, raw_request_typed_dict)
    else:
        return RawRequestTypedDict(
            error=received_exception,
        )


def jsonify_tools(tools: Sequence[object]) -> list[dict[str, object]]:
    """
    Fixes https://github.com/BerriAI/litellm/issues/9321

    Where user passes in a pydantic base model
    """
    new_tools: Final[list[dict]] = []
    for tool in tools:
        if isinstance(tool, BaseModel):
            tool = tool.model_dump(exclude_none=True)
        elif isinstance(tool, dict):
            tool = tool.copy()
        if isinstance(tool, dict):
            new_tools.append(tool)
    return new_tools


def get_empty_usage() -> Usage:
    return Usage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
    )


def should_run_mock_completion(
    mock_response: object | None,
    mock_tool_calls: object | None,
    mock_timeout: object | None,
) -> bool:
    if mock_response or mock_tool_calls or mock_timeout:
        return True
    return False


def __getattr__(name: str) -> object:
    from litellm._lazy_imports import resolve_lazy_attribute

    return resolve_lazy_attribute(__name__, name)
