"""
WebSearch Interception Handler

CustomLogger that intercepts WebSearch tool calls for models that don't
natively support web search (e.g., Bedrock/Claude) and executes them
server-side using litellm router's search tools.
"""

import asyncio
import math
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, TypedDict, TypeVar, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import Never, ReadOnly

import litellm
from litellm._internal_context import billed_separately
from litellm._logging import verbose_logger
from litellm.anthropic_interface import messages as anthropic_messages
from litellm.constants import LITELLM_WEB_SEARCH_TOOL_NAME
from litellm.integrations.custom_guardrail import web_search_was_denied
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception.tools import (
    get_litellm_web_search_tool,
    get_litellm_web_search_tool_openai,
    get_litellm_web_search_tool_responses,
    is_anthropic_native_web_search_tool,
    is_chat_completion_request_web_search_tool,
    is_web_search_tool,
    is_web_search_tool_chat_completion,
    is_web_search_tool_responses,
)
from litellm.integrations.websearch_interception.transformation import (
    WebSearchTransformation,
    domain_host,
)
from litellm.litellm_core_utils.agentic_loop_settings import (
    DEFAULT_MAX_AGENTIC_LOOPS,
    validated_max_agentic_loops,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    allowed_tools_tool_choice_in_auto_mode,
    allowed_tools_tool_choice_kept_on_follow_up,
    allowed_tools_tool_choice_with_builtin_as_function,
    allowed_tools_tool_choice_without,
    is_allowed_tools_tool_choice,
)
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    drops_unsupported_params,
    qualify_provider_stripped_model,
)
from litellm.litellm_core_utils.fallback_utils import uses_fallbacks
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.litellm_core_utils.model_param_helper import peek_reasoning_summary_aliases
from litellm.litellm_core_utils.provider_affinity import sent_session_kwargs
from litellm.litellm_core_utils.reasoning_effort_capability import (
    RequestedReasoningEffort,
    model_group_from_metadata,
    resolve_chat_reasoning,
)
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.messages.convertible_blocks import non_string_user_text_error
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse
from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import AmazonAnthropicClaudeConfig
from litellm.llms.bedrock.common_utils import get_bedrock_chat_config
from litellm.responses.bridge_check import (
    bridge_reasoning_effort,
    chat_completion_ends_in_responses_api,
    str_keyed_mapping,
)
from litellm.router_api import fallback_chain, fallback_target_name
from litellm.types.integrations.custom_logger import (
    CHAT_COMPLETION_AGENTIC_SURFACE,
    RESPONSES_AGENTIC_SURFACE,
    WEBSEARCH_CONVERTED_STREAM_KEY,
    WEBSEARCH_INTERCEPTION_PREFIX,
    WEBSEARCH_STREAM_OPTIONS_KEY,
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
    as_converted_stream,
    bridged_from_chat_completion,
)
from litellm.types.integrations.websearch_interception import (
    AnthropicSearchQuery,
    AnthropicServerToolUseBlock,
    RichWebSearchInput,
    SearchFailed,
    SearchOutcome,
    WebSearchDomainFilter,
    WebSearchInterceptionConfig,
)
from litellm.types.llms.anthropic import AnthropicThinkingParam
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAudioParam,
    ChatCompletionPredictionContentParam,
    OpenAIWebSearchOptions,
)
from litellm.types.utils import (
    AgenticLoopParams,
    CallTypes,
    LlmProviders,
    StandardLoggingUserAPIKeyMetadata,
)
from litellm.utils import ProviderConfigManager, supports_function_calling

if TYPE_CHECKING:
    from aiohttp import ClientSession

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.anthropic_messages.transformation import (
        BaseAnthropicMessagesConfig,
    )
    from litellm.router import Router
    from litellm.types.llms.anthropic_messages.anthropic_response import (
        AnthropicMessagesResponse,
    )
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.utils import ModelResponse
    from litellm.utils import CustomStreamWrapper

# Key used to flag, on per-request kwargs, that the originating client sent
# an Anthropic-native ``web_search_*`` tool — meaning the final response
# should include ``web_search_tool_result`` content blocks so the client
# (e.g. Claude Desktop's citations panel) can render sources.
WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY: Final = "_websearch_interception_emit_native_blocks"

# Key on ``AgenticLoopPlan.metadata`` carrying the list of pre-built
# ``web_search_tool_result`` blocks to inject into the final response.
WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY: Final = "websearch_native_blocks"

WEBSEARCH_DOMAIN_FILTER_KEY: Final = "_litellm_websearch_domain_filter"

_RESPONSE_CONTENT_FIELD: Final = "content"

_OPTIONAL_PARAMS: Final = TypeAdapter(Mapping[str, object])
_PARAM_NAMES: Final = TypeAdapter(list[str])

_CLAUDE_CODE_WEB_SEARCH_PROMPT_PREFIX: Final = "Perform a web search for the query:"

_EVERY_PROVIDER: Final = "*"

_ResponseT = TypeVar("_ResponseT")


class _PlanMetadataView(TypedDict):
    websearch_native_blocks: Sequence[Mapping[str, object]] | None


class _AgenticLoopParamsView(TypedDict):
    agentic_loop_params: AgenticLoopParams


class _WebSearchSettingsView(TypedDict):
    websearch_interception_params: WebSearchInterceptionConfig


def _caller_model(model: str, logging_obj: "LiteLLMLoggingObj | None", kwargs: Mapping[str, object]) -> str:
    agentic_view: Final[_AgenticLoopParamsView] = {
        "agentic_loop_params": logging_obj.model_call_details.get("agentic_loop_params", {}) if logging_obj else {}
    }
    recorded_model: Final = agentic_view["agentic_loop_params"].get("model")
    custom_llm_provider: Final = kwargs.get("custom_llm_provider")
    return qualify_provider_stripped_model(
        recorded_model if isinstance(recorded_model, str) and recorded_model else model,
        custom_llm_provider if isinstance(custom_llm_provider, str) else "",
    )


class _SearchToolLitellmParams(TypedDict, total=False):
    search_provider: ReadOnly[str | None]


class _SearchToolConfig(TypedDict, total=False):
    search_tool_name: ReadOnly[str]
    litellm_params: ReadOnly[_SearchToolLitellmParams | None]


class _LitellmParamsProviderView(TypedDict, total=False):
    custom_llm_provider: ReadOnly[str]


class _DeploymentCallKwargsView(TypedDict):
    custom_llm_provider: ReadOnly[str]
    litellm_params: ReadOnly[_LitellmParamsProviderView]
    model: ReadOnly[str]


class _RequestToolsView(TypedDict):
    tools: ReadOnly[object]


class _AcreateNamedParams(TypedDict, total=False):
    metadata: ReadOnly[Never]
    stop_sequences: ReadOnly[Never]
    stream: ReadOnly[bool | None]
    system: ReadOnly[str | None]
    temperature: ReadOnly[float | None]
    thinking: ReadOnly[Never]
    tool_choice: ReadOnly[Never]
    tools: ReadOnly[Never]
    top_k: ReadOnly[int | None]
    top_p: ReadOnly[float | None]
    container: ReadOnly[Never]


class _AsearchNamedParams(TypedDict, total=False):
    max_results: ReadOnly[int | None]
    search_domain_filter: ReadOnly[list[str] | None]  # mutable-ok: asearch takes list[str]
    max_tokens_per_page: ReadOnly[int | None]
    country: ReadOnly[str | None]
    api_key: ReadOnly[str | None]
    api_base: ReadOnly[str | None]
    timeout: ReadOnly[float | None]
    extra_headers: ReadOnly[Never]


class _AcompletionNamedParams(TypedDict, total=False):
    functions: ReadOnly[Never]
    function_call: ReadOnly[str | None]
    timeout: ReadOnly[float | None]
    temperature: ReadOnly[float | None]
    top_p: ReadOnly[float | None]
    n: ReadOnly[int | None]
    stream: ReadOnly[bool | None]
    stream_options: ReadOnly[Never]
    stop: ReadOnly[Never]
    max_tokens: ReadOnly[int | None]
    max_completion_tokens: ReadOnly[int | None]
    modalities: ReadOnly[Never]
    prediction: ReadOnly[ChatCompletionPredictionContentParam | None]
    audio: ReadOnly[ChatCompletionAudioParam | None]
    presence_penalty: ReadOnly[float | None]
    frequency_penalty: ReadOnly[float | None]
    logit_bias: ReadOnly[Never]
    user: ReadOnly[str | None]
    response_format: ReadOnly[Never]
    seed: ReadOnly[int | None]
    tools: ReadOnly[Never]
    tool_choice: ReadOnly[Never]
    parallel_tool_calls: ReadOnly[bool | None]
    logprobs: ReadOnly[bool | None]
    top_logprobs: ReadOnly[int | None]
    deployment_id: ReadOnly[str | None]
    reasoning_effort: ReadOnly[Literal["none", "minimal", "low", "medium", "high", "xhigh", "default"] | None]
    verbosity: ReadOnly[Literal["low", "medium", "high"] | None]
    safety_identifier: ReadOnly[str | None]
    service_tier: ReadOnly[str | None]
    store: ReadOnly[bool | None]
    prompt_cache_key: ReadOnly[str | None]
    base_url: ReadOnly[str | None]
    api_version: ReadOnly[str | None]
    api_key: ReadOnly[str | None]
    model_list: ReadOnly[Never]
    extra_headers: ReadOnly[Never]
    thinking: ReadOnly[AnthropicThinkingParam | None]
    web_search_options: ReadOnly[OpenAIWebSearchOptions | None]
    include_server_side_tool_invocations: ReadOnly[bool | None]
    shared_session: ReadOnly["ClientSession | None"]
    enable_json_schema_validation: ReadOnly[bool | None]


_NO_ACREATE_NAMED: Final[_AcreateNamedParams] = {}
_NO_ASEARCH_NAMED: Final[_AsearchNamedParams] = {}


_TOOLS_ADAPTER: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_DOMAINS_ADAPTER: Final = TypeAdapter(tuple[str, ...])


def _domain_entries(value: object) -> tuple[str, ...]:
    try:
        entries: Final = _DOMAINS_ADAPTER.validate_python(value or ())
    except ValidationError:
        return ()
    return tuple(entry.strip() for entry in entries if entry.strip())


def _web_search_domain_filter(tools: object) -> WebSearchDomainFilter | None:
    try:
        validated_tools: Final = _TOOLS_ADAPTER.validate_python(tools)
    except ValidationError:
        return None
    native_tools: Final = tuple(tool for tool in validated_tools if is_anthropic_native_web_search_tool(tool))
    domain_filter: Final = WebSearchDomainFilter(
        allowed=tuple(chain.from_iterable(_domain_entries(tool.get("allowed_domains")) for tool in native_tools)),
        blocked=tuple(chain.from_iterable(_domain_entries(tool.get("blocked_domains")) for tool in native_tools)),
    )
    return domain_filter if domain_filter.allowed or domain_filter.blocked else None


def _as_str_mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None  # pyright: ignore[reportUnknownVariableType]  # str-keyed request metadata is not narrowable from object


_PROVIDERS_VERIFIED_TO_ANSWER_WITHOUT_SEARCH: Final = frozenset(
    {
        LlmProviders.ANTHROPIC.value,
        LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value,
        LlmProviders.AZURE_AI.value,
        LlmProviders.BEDROCK.value,
        LlmProviders.GEMINI.value,
        LlmProviders.OPENAI.value,
        LlmProviders.VERTEX_AI.value,
    }
)

_PROVIDERS_VERIFIED_TO_ANSWER_CHAT_WITHOUT_SEARCH: Final = _PROVIDERS_VERIFIED_TO_ANSWER_WITHOUT_SEARCH | frozenset(
    {LlmProviders.AZURE.value, LlmProviders.CHATGPT.value}
)

_PROVIDERS_VERIFIED_TO_SEARCH_THROUGH_WEB_SEARCH_OPTIONS: Final = frozenset(
    {LlmProviders.OPENAI.value, LlmProviders.AZURE.value, LlmProviders.CHATGPT.value}
)


def _providers_verified_to_answer_without_search(api_surface: str) -> frozenset[str]:
    if api_surface == CHAT_COMPLETION_AGENTIC_SURFACE:
        return _PROVIDERS_VERIFIED_TO_ANSWER_CHAT_WITHOUT_SEARCH
    return _PROVIDERS_VERIFIED_TO_ANSWER_WITHOUT_SEARCH


_SEARCH_LIMIT_REACHED: Final = SearchFailed(
    error_code="max_uses_exceeded",
    message=(
        "this turn has used its maximum number of web searches (max_uses_exceeded). "
        "Web search is no longer available in this turn, so answer now using only the search results above."
    ),
)

_TOOL_MAPPINGS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_STR_KEYED_MAPPING: Final = TypeAdapter(Mapping[str, object])
_THINKING: Final = TypeAdapter(AnthropicThinkingParam)


def _names_a_search_provider(search_tool: Mapping[str, object]) -> bool:
    params: Final = _as_str_mapping(search_tool.get("litellm_params"))
    return params is not None and bool(params.get("search_provider"))


def _agentic_loop_setting(kwargs: Mapping[str, object], key: str) -> object:
    top_level: Final = kwargs.get(key)
    if top_level is not None:
        return top_level
    metadata: Final = _as_str_mapping(kwargs.get("litellm_metadata"))
    return None if metadata is None else metadata.get(key)


def _tools_without_search(
    tools: object, is_search_tool: Callable[[Mapping[str, object]], bool]
) -> tuple[Mapping[str, object], ...]:
    return tuple(tool for tool in _TOOL_MAPPINGS.validate_python(tools or ()) if not is_search_tool(tool))


@dataclass(frozen=True, slots=True)
class _FollowupLoopPosition:
    depth: int
    max_loops: int

    @property
    def is_past_cap(self) -> bool:
        return self.depth > self.max_loops

    def as_metadata(
        self, kwargs: Mapping[str, object]
    ) -> dict[str, object]:  # mutable-ok: logging merges spend keys into litellm_metadata in place
        return {
            **(_as_str_mapping(kwargs.get("litellm_metadata")) or {}),
            "_agentic_loop_depth": self.depth,
            "max_agentic_loops": self.max_loops,
        }


@dataclass(frozen=True, slots=True)
class _ParentRequestCorrelation:
    """Correlation ids of the LLM request that triggered an intercepted search, so the search's
    own spend log row and traces land under the same session/trace instead of a fresh one."""

    session_id: str | None
    trace_id: str | None
    parent_request_id: str | None
    parent_otel_span: object | None

    def as_search_metadata(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                key: value
                for key, value in (
                    ("session_id", self.session_id),
                    ("trace_id", self.trace_id),
                    ("parent_request_id", self.parent_request_id),
                    ("litellm_parent_otel_span", self.parent_otel_span),
                )
                if value is not None
            }
        )

    def as_search_kwargs(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                key: value
                for key, value in (("litellm_session_id", self.session_id), ("litellm_trace_id", self.trace_id))
                if value is not None
            }
        )


_NO_ACOMPLETION_NAMED: Final[_AcompletionNamedParams] = {}


def _tool_choice_naming_litellm_web_search(
    kwargs: Mapping[str, object], is_search_tool: Callable[[Mapping[str, object]], bool]
) -> Mapping[str, object]:
    if "tool_choice" not in kwargs:
        return MappingProxyType({})
    return {
        "tool_choice": allowed_tools_tool_choice_with_builtin_as_function(
            kwargs["tool_choice"], is_search_tool, LITELLM_WEB_SEARCH_TOOL_NAME
        )
    }


def _forces_responses_web_search(tool_choice: object) -> bool:
    choice: Final = _as_str_mapping(tool_choice)
    return choice is not None and is_web_search_tool_responses(choice)


def _responses_tool_choice_naming_litellm_web_search(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    if _forces_responses_web_search(kwargs.get("tool_choice")):
        return MappingProxyType({"tool_choice": {"type": "function", "name": LITELLM_WEB_SEARCH_TOOL_NAME}})
    return _tool_choice_naming_litellm_web_search(kwargs, is_web_search_tool_responses)


def _chat_tool_choice_naming_litellm_web_search(
    kwargs: Mapping[str, object], custom_llm_provider: str
) -> Mapping[str, object]:
    if _forces_responses_web_search(kwargs.get("tool_choice")):
        if not _model_accepts_param("tool_choice", kwargs, str(kwargs.get("model")), custom_llm_provider):
            return MappingProxyType({})
        return MappingProxyType(
            {"tool_choice": {"type": "function", "function": {"name": LITELLM_WEB_SEARCH_TOOL_NAME}}}
        )
    return _tool_choice_naming_litellm_web_search(kwargs, is_chat_completion_request_web_search_tool)


def _kept_allowed_tools_tool_choice(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    return allowed_tools_tool_choice_kept_on_follow_up(optional_params.get("tool_choice"))


def _responses_tool_choice_once_a_search_ran(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    tool_choice: Final = optional_params.get("tool_choice")
    if _forces_responses_web_search(tool_choice):
        return MappingProxyType({"tool_choice": "auto"})
    if tool_choice == "required":
        # "required" can still be met by a tool of the client's own; with only the search left it would search forever
        client_tools: Final = _tools_without_search(optional_params.get("tools"), is_web_search_tool_responses)
        return MappingProxyType({"tool_choice": "required" if client_tools else "auto"})
    return _kept_allowed_tools_tool_choice(optional_params)


def _auto_keeping_parallel_tool_use_limit(tool_choice: object, auto_choice: str | Mapping[str, str]) -> object:
    choice: Final = _as_str_mapping(tool_choice)
    if isinstance(auto_choice, str) or choice is None or "disable_parallel_tool_use" not in choice:
        return auto_choice
    return {**auto_choice, "disable_parallel_tool_use": choice["disable_parallel_tool_use"]}


def _tool_choice_once_a_search_ran(
    tools: object, tool_choice: object, is_search_tool: Callable[[Mapping[str, object]], bool]
) -> object:
    choice: Final = _as_str_mapping(tool_choice)
    if choice is None:
        return tool_choice
    search_tool_names: Final = {
        tool.get("name") for tool in _TOOL_MAPPINGS.validate_python(tools or ()) if is_search_tool(tool)
    }
    if choice.get("type") == "any" or (choice.get("type") == "tool" and choice.get("name") in search_tool_names):
        return _auto_keeping_parallel_tool_use_limit(tool_choice, {"type": "auto"})
    return tool_choice


def _without_tool_only_chat_params(tool_params: Mapping[str, object]) -> Mapping[str, object]:
    if tool_params.get("tools") is not None:
        return tool_params
    return {**tool_params, "parallel_tool_calls": None}


def _is_litellm_web_search_function_responses(tool: Mapping[str, object]) -> bool:
    return tool.get("type") == "function" and tool.get("name") == LITELLM_WEB_SEARCH_TOOL_NAME


def _kept_on_the_responses_agentic_loop(
    kwargs: Mapping[str, object], tools: Sequence[Mapping[str, object]]
) -> Mapping[str, object]:
    chat_side_runs_the_search_loop: Final = any(_is_litellm_web_search_function_responses(tool) for tool in tools)
    if not bridged_from_chat_completion(kwargs) or chat_side_runs_the_search_loop:
        return kwargs
    return {key: value for key, value in kwargs.items() if key != "_agentic_loop_api_surface"}


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _deployment_drops_web_search_options(kwargs: Mapping[str, object]) -> bool:
    additional_drop_params: Final = kwargs.get("additional_drop_params")
    return isinstance(additional_drop_params, (list, tuple)) and "web_search_options" in additional_drop_params


def _model_accepts_param(param: str, kwargs: Mapping[str, object], model: str, custom_llm_provider: str) -> bool:
    if param in allowed_openai_param_names(kwargs.get("allowed_openai_params")):
        return True
    model_info: Final = str_keyed_mapping(kwargs.get("model_info"))
    resolved_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
    deployment_base_model: Final = model_info.get("base_model") if model_info is not None else None
    supported: Final = _PARAM_NAMES.validate_python(
        litellm.get_supported_openai_params(
            model=resolved_model.removeprefix("responses/"),
            custom_llm_provider=provider,
            base_model=_optional_str(kwargs.get("base_model")) or _optional_str(deployment_base_model),
        )
        or []
    )
    return param in supported


def _web_search_options_pass_the_param_check(
    kwargs: Mapping[str, object], model: str, custom_llm_provider: str
) -> bool:
    return not _deployment_drops_web_search_options(kwargs) and _model_accepts_param(
        "web_search_options", kwargs, model, custom_llm_provider
    )


def _hands_the_request_to_another_model(kwargs: Mapping[str, object]) -> bool:
    context_window_fallbacks: Final = str_keyed_mapping(kwargs.get("context_window_fallback_dict")) or {}
    return uses_fallbacks(kwargs) or kwargs.get("model") in context_window_fallbacks


def _searches_through_web_search_options_on_the_responses_api(
    kwargs: Mapping[str, object], tools: Sequence[Mapping[str, object]], custom_llm_provider: str
) -> bool:
    if _hands_the_request_to_another_model(kwargs):
        return False
    model: Final = _optional_str(kwargs.get("model"))
    if (
        kwargs.get("web_search_options") is None
        or model is None
        or custom_llm_provider not in _PROVIDERS_VERIFIED_TO_SEARCH_THROUGH_WEB_SEARCH_OPTIONS
    ):
        return False
    model_info: Final = str_keyed_mapping(kwargs.get("model_info"))
    api_base: Final = _optional_str(kwargs.get("api_base"))
    return chat_completion_ends_in_responses_api(
        model,
        custom_llm_provider,
        model_info,
        tools=tools,
        reasoning_effort=bridge_reasoning_effort(
            _reasoning_effort_the_deployment_is_sent(kwargs, model, custom_llm_provider, model_info),
            kwargs.get("extra_body"),
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
        ),
        reasoning_summary=peek_reasoning_summary_aliases(kwargs),
        api_base=api_base,
        base_model=_optional_str(kwargs.get("base_model")),
    ) and _web_search_options_pass_the_param_check(kwargs, model, custom_llm_provider)


def _is_bedrock_invoke_claude(model: str, custom_llm_provider: str) -> bool:
    resolved_model, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
    return provider == LlmProviders.BEDROCK.value and isinstance(
        get_bedrock_chat_config(resolved_model), AmazonAnthropicClaudeConfig
    )


def _accepts_tool_choice_none(model: str, custom_llm_provider: object) -> bool:
    if custom_llm_provider != LlmProviders.BEDROCK.value:
        return True
    resolved_model, _ = resolve_model_and_provider_for_metadata(model, LlmProviders.BEDROCK.value)
    return isinstance(get_bedrock_chat_config(resolved_model), AnthropicConfig)


def _tool_choice_leaves_room_for_a_search(tool_choice: object) -> bool:
    return tool_choice in (None, "auto") or _forces_responses_web_search(tool_choice)


def _request_rules_out_an_added_search(kwargs: Mapping[str, object]) -> bool:
    return _deployment_drops_web_search_options(kwargs) or not _tool_choice_leaves_room_for_a_search(
        kwargs.get("tool_choice")
    )


def _streams_or_drops_unsupported_params(kwargs: Mapping[str, object]) -> bool:
    return bool(kwargs.get("stream")) or drops_unsupported_params(kwargs.get("drop_params"))


def _model_can_call_the_search_tool(kwargs: Mapping[str, object], model: str, custom_llm_provider: str) -> bool:
    model_info: Final = str_keyed_mapping(kwargs.get("model_info"))
    deployment_base_model: Final = model_info.get("base_model") if model_info is not None else None
    cost_map_model: Final = _optional_str(kwargs.get("base_model")) or _optional_str(deployment_base_model) or model
    return _model_accepts_param("tools", kwargs, model, custom_llm_provider) and supports_function_calling(
        cost_map_model, custom_llm_provider
    )


def _proxy_llm_router() -> "Router | None":
    if "litellm.proxy.proxy_server" not in sys.modules:
        return None
    from litellm.proxy.proxy_server import llm_router

    return llm_router


def _needs_interception_to_search_through_web_search_options(
    kwargs: Mapping[str, object], custom_llm_provider: str
) -> bool:
    if (
        _request_rules_out_an_added_search(kwargs)
        or _hands_the_request_to_another_model(kwargs)
        or web_search_was_denied(kwargs)
    ):
        return False
    model: Final = _optional_str(kwargs.get("model"))
    if (
        kwargs.get("web_search_options") is None
        or model is None
        or custom_llm_provider in _PROVIDERS_VERIFIED_TO_SEARCH_THROUGH_WEB_SEARCH_OPTIONS
    ):
        return False
    if _streams_or_drops_unsupported_params(kwargs) and not _model_can_call_the_search_tool(
        kwargs, model, custom_llm_provider
    ):
        return False
    return _is_bedrock_invoke_claude(model, custom_llm_provider) or not _model_accepts_param(
        "web_search_options", kwargs, model, custom_llm_provider
    )


def _requested_thinking(thinking: object) -> AnthropicThinkingParam | None:
    if thinking is None:
        return None
    try:
        return _THINKING.validate_python(thinking)
    except ValidationError:
        return None


def _reasoning_effort_the_deployment_is_sent(
    kwargs: Mapping[str, object], model: str, custom_llm_provider: str, model_info: Mapping[str, object] | None
) -> RequestedReasoningEffort:
    reasoning_effort: Final = kwargs.get("reasoning_effort")
    return resolve_chat_reasoning(
        _optional_str(reasoning_effort) or str_keyed_mapping(reasoning_effort),
        _requested_thinking(kwargs.get("thinking")),
        str_keyed_mapping(kwargs.get("output_config")),
        model=model.removeprefix(f"{custom_llm_provider}/"),
        custom_llm_provider=custom_llm_provider,
        deployment_model_info=model_info,
        model_group=model_group_from_metadata(kwargs.get("metadata"), kwargs.get("litellm_metadata")),
        drop_params=drops_unsupported_params(kwargs.get("drop_params")),
    ).effort.value


def _with_web_search_options_as_a_web_search_tool(
    kwargs: Mapping[str, object], tools: Sequence[Mapping[str, object]]
) -> Mapping[str, object]:
    already_searches: Final = any(is_chat_completion_request_web_search_tool(tool) for tool in tools)
    return {
        **{key: value for key, value in kwargs.items() if key != "web_search_options"},
        "tools": [*tools] if already_searches else [*tools, {"type": "web_search"}],
    }


def _uses_native_messages_streaming(
    model: str,
    kwargs: Mapping[str, object],
    call_type: CallTypes | None,
    custom_llm_provider: str,
) -> bool:
    if call_type != CallTypes.anthropic_messages:
        return False
    from litellm.llms.anthropic.messages.native.handler import serves_messages_natively

    return serves_messages_natively(model, {**kwargs, "custom_llm_provider": custom_llm_provider})


class WebSearchInterceptionLogger(CustomLogger):
    """
    CustomLogger that intercepts WebSearch tool calls for models that don't
    natively support web search.

    Implements agentic loop:
    1. Detects WebSearch tool_use in model response
    2. Executes litellm.asearch() for each query using router's search tools
    3. Makes follow-up request with search results
    4. Returns final response
    """

    wants_chat_completion_hooks_on_bridged_chat: ClassVar[bool] = True
    server_fulfilled_tool_names: ClassVar[frozenset[str]] = frozenset({LITELLM_WEB_SEARCH_TOOL_NAME})

    def __init__(
        self,
        enabled_providers: list[LlmProviders | str] | None = None,
        search_tool_name: str | None = None,
        max_agentic_loops: int | None = None,
    ):
        """
        Args:
            enabled_providers: LLM providers to enable interception for, as LlmProviders values
                              or provider name strings. "*" enables every provider.
                              If None or empty, only Bedrock is intercepted.
            search_tool_name: Name of search tool configured in router's search_tools.
                             If None, will attempt to use first available search tool.
            max_agentic_loops: How many rounds of searching one intercepted /v1/messages turn may run.
                              A deployment's own max_agentic_loops overrides it, and chat and
                              Responses use only that one. If None, LiteLLM's default of 3 applies.
        """
        super().__init__()
        # Convert enum values to strings for comparison
        if not enabled_providers:
            self.enabled_providers = [LlmProviders.BEDROCK.value]
        else:
            self.enabled_providers = [p.value if isinstance(p, LlmProviders) else p for p in enabled_providers]
        self.search_tool_name = search_tool_name
        self.max_agentic_loops = self._validated_max_agentic_loops(max_agentic_loops)
        self._request_has_websearch = False  # Track if current request has web search

    def _intercepts(self, custom_llm_provider: str) -> bool:
        return _EVERY_PROVIDER in self.enabled_providers or custom_llm_provider in self.enabled_providers

    @staticmethod
    def _validated_max_agentic_loops(max_agentic_loops: object) -> int | None:
        """
        Reject loop ceilings the agentic loop cannot honor, at config load time.
        """
        return validated_max_agentic_loops(max_agentic_loops, field="websearch_interception_params.max_agentic_loops")

    def _followup_loop_position(
        self, kwargs: Mapping[str, object], feature_max_loops: int | None
    ) -> _FollowupLoopPosition:
        incoming_depth: Final = _agentic_loop_setting(kwargs, "_agentic_loop_depth")
        configured_max: Final = validated_max_agentic_loops(
            _agentic_loop_setting(kwargs, "max_agentic_loops"), field="litellm_params.max_agentic_loops"
        )
        return _FollowupLoopPosition(
            depth=(int(incoming_depth) if isinstance(incoming_depth, (int, str)) else 0) + 1,
            max_loops=next(
                ceiling
                for ceiling in (configured_max, feature_max_loops, DEFAULT_MAX_AGENTIC_LOOPS)
                if ceiling is not None
            ),
        )

    def answers_tool_calls_at_agentic_loop_cap(self, custom_llm_provider: str, api_surface: str) -> bool:
        return custom_llm_provider in _providers_verified_to_answer_without_search(api_surface) and (
            custom_llm_provider != LlmProviders.BEDROCK.value or litellm.bedrock_neutralize_orphaned_tool_blocks
        )

    def _is_capped_call(
        self,
        custom_llm_provider: object,
        kwargs: Mapping[str, object],
        feature_max_loops: int | None,
        api_surface: str,
    ) -> bool:
        if not isinstance(custom_llm_provider, str) or not self.answers_tool_calls_at_agentic_loop_cap(
            custom_llm_provider, api_surface
        ):
            return False
        return self._followup_loop_position(kwargs, feature_max_loops).is_past_cap

    def _with_max_agentic_loops(
        self, kwargs: Mapping[str, object]
    ) -> dict[str, object]:  # mutable-ok: deployment hooks hand the call's kwargs dict back to the caller
        if self.max_agentic_loops is None or kwargs.get("max_agentic_loops") is not None:
            return dict(kwargs)
        return {**kwargs, "max_agentic_loops": self.max_agentic_loops}

    @classmethod
    def _tool_choice_within(
        cls,
        tool_choice: object,
        remaining_tools: Sequence[Mapping[str, object]],
        auto_choice: str | Mapping[str, str],
    ) -> object:
        match tool_choice:
            case "required" | {"type": "any"}:
                return _auto_keeping_parallel_tool_use_limit(tool_choice, auto_choice)
            case _ if is_allowed_tools_tool_choice(tool_choice):
                return allowed_tools_tool_choice_in_auto_mode(tool_choice)
            case _:
                return cls._tool_choice_naming_a_remaining_tool(tool_choice, remaining_tools, auto_choice)

    @classmethod
    def _tool_choice_naming_a_remaining_tool(
        cls,
        tool_choice: object,
        remaining_tools: Sequence[Mapping[str, object]],
        auto_choice: str | Mapping[str, str],
    ) -> object:
        choice: Final = _as_str_mapping(tool_choice)
        chosen_name: Final = None if choice is None else cls._tool_name(choice)
        if chosen_name is None or chosen_name in {cls._tool_name(tool) for tool in remaining_tools}:
            return tool_choice
        return _auto_keeping_parallel_tool_use_limit(tool_choice, auto_choice)

    @classmethod
    def _final_followup_tool_params(
        cls,
        tools: object,
        tool_choice: object,
        is_search_tool: Callable[[Mapping[str, object]], bool],
        no_tools_choice: str | Mapping[str, str],
        auto_choice: str | Mapping[str, str],
        accepts_no_tools_choice: bool,
    ) -> Mapping[str, object]:
        remaining_tools: Final = _tools_without_search(tools, is_search_tool)
        remaining_choice: Final = allowed_tools_tool_choice_without(tool_choice, is_search_tool)
        if not remaining_tools or remaining_choice == "none":
            return MappingProxyType(
                {"tools": None, "tool_choice": no_tools_choice if accepts_no_tools_choice else None}
            )
        return MappingProxyType(
            {
                "tools": [dict(tool) for tool in remaining_tools],
                "tool_choice": cls._tool_choice_within(remaining_choice, remaining_tools, auto_choice),
            }
        )

    async def try_short_circuit_search(
        self,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        custom_llm_provider: str | None,
        kwargs: Mapping[str, object] | None = None,
    ) -> dict[str, object] | None:
        """
        Short-circuit web-search-only requests by executing the search directly.

        Claude Code sends web search as a separate, standalone /v1/messages
        request with a simple prompt and only web_search tool(s). For providers
        that don't natively support web search (e.g. github_copilot), there is
        no need to route this through the backend LLM — we can detect the
        pattern, execute the search via Tavily/Perplexity, and return a
        synthetic Anthropic response immediately.

        Args:
            model: Model name from the request
            messages: Messages list from the request
            tools: Tools list from the request
            custom_llm_provider: Provider name

        Returns:
            An AnthropicMessagesResponse dict if short-circuited, or None to
            continue normal processing.
        """
        if not tools:
            return None

        # Check if provider is in enabled list
        provider_str: Final = custom_llm_provider or ""
        if not self._intercepts(provider_str):
            return None

        # Only short-circuit for providers whose Anthropic Messages agentic loop
        # does not run web_search itself. Providers that have a
        # BaseAnthropicMessagesConfig which handles web search natively (bedrock,
        # vertex_ai, azure_ai, anthropic) already perform the search plus a
        # follow-up LLM synthesis step; short-circuiting those would skip that
        # synthesis and return raw search text — a regression for existing users.
        #
        # github_copilot has a BaseAnthropicMessagesConfig (added for thinking
        # passthrough) but does not handle web_search natively, so its config
        # returns handles_web_search_natively() == False and we still short-circuit
        # web-search-only requests against it.
        try:
            provider_enum: Final = LlmProviders(provider_str)
            anthropic_config: Final = ProviderConfigManager.get_provider_anthropic_messages_config(
                model=model, provider=provider_enum
            )
            if anthropic_config is not None and anthropic_config.handles_web_search_natively():
                verbose_logger.debug(
                    "WebSearchInterception: Skipping short-circuit for %s (provider handles web search natively via the agentic loop)",
                    provider_str,
                )
                return None
        except (ValueError, Exception):
            pass  # unknown provider enum → safe to short-circuit

        # All tools must be web search tools
        if not all(is_web_search_tool(t) for t in tools):
            return None

        # Extract search query from the last user message
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            get_last_user_message,
        )

        chat_messages: Final = cast(list[AllMessageValues], messages)
        if non_string_user_text_error(chat_messages) is not None:
            return None
        last_user_message: Final = get_last_user_message(chat_messages) or ""
        query: Final = last_user_message.removeprefix(_CLAUDE_CODE_WEB_SEARCH_PROMPT_PREFIX).strip()
        if not query:
            return None

        verbose_logger.debug(
            "WebSearchInterception: Short-circuit search detected (provider=%s, query='%s')", provider_str, query
        )

        # Native clients (Claude Desktop / Cowork / Anthropic SDK) make a
        # standalone /v1/messages sub-request just for the search, and they
        # expect the response in native shape with server_tool_use +
        # web_search_tool_result content blocks so the citations panel can
        # render. The agentic-loop post-hook never fires on this path because
        # there is no model call — emit the native blocks here instead.
        native_tool: Final = next(
            (t for t in tools if is_anthropic_native_web_search_tool(t)),
            None,
        )
        emit_native_blocks: Final = native_tool is not None or (
            kwargs is not None and bool(kwargs.get(WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY))
        )

        outcome: Final = await self._short_circuit_search_outcome(query, kwargs=kwargs)
        search_result_text: Final = WebSearchTransformation.search_outcome_text(outcome)

        content: Final[list[dict[str, object]]] = []
        if emit_native_blocks:
            tool_use_id: Final = f"srvtoolu_{uuid.uuid4().hex}"
            tool_name: Final = (native_tool.get("name") if native_tool is not None else None) or "web_search"
            content.append(
                {
                    "type": "server_tool_use",
                    "id": tool_use_id,
                    "name": tool_name,
                    "input": {"query": query},
                }
            )
            content.append(
                WebSearchTransformation.build_web_search_outcome_block(
                    tool_use_id=tool_use_id, outcome=outcome, with_snippets=False
                )
            )
        content.append({"type": "text", "text": search_result_text})

        response: Final[dict[str, object]] = {
            "id": f"msg_{uuid.uuid4()}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }

        verbose_logger.debug(
            "WebSearchInterception: Short-circuit search completed, returning synthetic response (%s chars, native_blocks=%s)",
            len(search_result_text),
            emit_native_blocks,
        )
        return response

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, Any], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        """
        Pre-call hook to convert native Anthropic web_search tools to regular tools.

        This prevents Bedrock from trying to execute web search server-side (which fails).
        Instead, we convert it to a regular tool so the model returns tool_use blocks
        that we can intercept and execute ourselves.
        """
        # Check if this is for an enabled provider
        # Try top-level kwargs first, then nested litellm_params, then derive from model name
        call_kwargs_view: Final[_DeploymentCallKwargsView] = {
            "custom_llm_provider": kwargs.get("custom_llm_provider", ""),
            "litellm_params": kwargs.get("litellm_params", {}),
            "model": kwargs.get("model", ""),
        }
        custom_llm_provider = call_kwargs_view["custom_llm_provider"] or call_kwargs_view["litellm_params"].get(
            "custom_llm_provider", ""
        )
        if not custom_llm_provider:
            try:
                _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=call_kwargs_view["model"])
            except Exception:
                custom_llm_provider = ""
        if not self._intercepts(custom_llm_provider):
            return None

        tools: Final[Sequence[dict[str, object]] | None] = kwargs.get("tools")
        if call_type == CallTypes.acompletion and (
            _searches_through_web_search_options_on_the_responses_api(kwargs, tools or (), custom_llm_provider)
            or await self._adds_a_search_for_web_search_options(kwargs, custom_llm_provider)
        ):
            return await self.async_pre_call_deployment_hook(
                dict(_with_web_search_options_as_a_web_search_tool(kwargs, tools or ())), call_type
            )

        # Check if request has tools with native web_search
        if not tools:
            return None

        if call_type in (CallTypes.responses, CallTypes.aresponses):
            return self._convert_responses_tools(kwargs=kwargs, tools=tools)

        is_search_tool: Final = (
            is_chat_completion_request_web_search_tool if call_type == CallTypes.acompletion else is_web_search_tool
        )
        has_websearch: Final = any(is_search_tool(t) for t in tools)

        if not has_websearch:
            return None

        verbose_logger.debug("WebSearchInterception: Converting native web_search tools to LiteLLM standard")

        # If the client sent an Anthropic-native web_search_* tool, mark the
        # request so the agentic loop emits native web_search_tool_result
        # blocks in the final response (matches async_pre_request_hook). This
        # deployment hook fires before async_pre_request_hook on some paths,
        # so flagging here ensures the signal isn't lost regardless of order.
        if any(is_anthropic_native_web_search_tool(t) for t in tools):
            kwargs[WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY] = True
        deployment_domain_filter: Final = _web_search_domain_filter(tools)
        if deployment_domain_filter is not None:
            kwargs[WEBSEARCH_DOMAIN_FILTER_KEY] = deployment_domain_filter  # rebind-ok: hook returns kwargs

        # Convert native/custom web_search tools to LiteLLM standard
        converted_tools: Final = [
            get_litellm_web_search_tool_openai() if is_search_tool(tool) else tool for tool in tools
        ]

        converted_request: Final = {
            **kwargs,
            "tools": converted_tools,
            **(
                _chat_tool_choice_naming_litellm_web_search(kwargs, custom_llm_provider)
                if call_type == CallTypes.acompletion
                else _tool_choice_naming_litellm_web_search(kwargs, lambda tool: is_search_tool(dict(tool)))
            ),
        }
        converted_kwargs: Final = (
            converted_request if call_type == CallTypes.acompletion else self._with_max_agentic_loops(converted_request)
        )

        if kwargs.get("stream") and not _uses_native_messages_streaming(
            model=call_kwargs_view["model"],
            kwargs=converted_kwargs,
            call_type=call_type,
            custom_llm_provider=custom_llm_provider,
        ):
            verbose_logger.debug("WebSearchInterception: deployment hook converting stream=True to stream=False")
            return as_converted_stream(converted_kwargs, WEBSEARCH_INTERCEPTION_PREFIX)

        return converted_kwargs

    async def _adds_a_search_for_web_search_options(
        self, kwargs: Mapping[str, object], custom_llm_provider: str
    ) -> bool:
        if not _needs_interception_to_search_through_web_search_options(kwargs, custom_llm_provider):
            return False
        return not _streams_or_drops_unsupported_params(kwargs) or await self._caller_may_use_the_search_tool(kwargs)

    async def _caller_may_use_the_search_tool(self, kwargs: Mapping[str, object]) -> bool:
        from litellm.proxy._types import ProxyException

        search_tool: Final = self._select_search_tool_from_router(llm_router=_proxy_llm_router())
        registered_search_provider: Final = (
            None if search_tool is None else (search_tool.get("litellm_params", {}) or {}).get("search_provider")
        )
        try:
            if search_tool is not None:
                await self._authorize_search_tool(search_tool=search_tool, kwargs=kwargs)
            if not registered_search_provider:
                self._authorize_unregistered_search_fallback(kwargs=kwargs)
        except ProxyException:
            return False
        return True

    def _convert_responses_tools(
        self, kwargs: Mapping[str, object], tools: Sequence[dict[str, object]]
    ) -> dict[str, object] | None:
        """Convert Responses API web search tools to the LiteLLM standard function tool."""
        if not any(is_web_search_tool_responses(tool) for tool in tools):
            return None

        verbose_logger.debug("WebSearchInterception: Converting Responses web_search tools to LiteLLM standard")

        converted_tools: Final = [
            get_litellm_web_search_tool_responses() if is_web_search_tool_responses(tool) else tool for tool in tools
        ]

        converted_kwargs: Final = {
            **_kept_on_the_responses_agentic_loop(kwargs, tools),
            "tools": converted_tools,
            **_responses_tool_choice_naming_litellm_web_search(kwargs),
        }

        if kwargs.get("stream"):
            verbose_logger.debug("WebSearchInterception: deployment hook converting stream=True to stream=False")
            return as_converted_stream(converted_kwargs, WEBSEARCH_INTERCEPTION_PREFIX)

        return converted_kwargs

    @classmethod
    def from_config_yaml(cls, config: WebSearchInterceptionConfig) -> "WebSearchInterceptionLogger":
        """
        Initialize WebSearchInterceptionLogger from proxy config.yaml parameters.

        Args:
            config: Configuration dictionary from litellm_settings.websearch_interception_params

        Returns:
            Configured WebSearchInterceptionLogger instance

        Example:
            From proxy_config.yaml:
                litellm_settings:
                  websearch_interception_params:
                    enabled_providers: ["bedrock"]
                    search_tool_name: "my-perplexity-search"
                    max_agentic_loops: 5

            Usage:
                config = litellm_settings.get("websearch_interception_params", {})
                logger = WebSearchInterceptionLogger.from_config_yaml(config)
        """
        # Extract parameters from config
        enabled_providers_str: Final = config.get("enabled_providers", None)
        search_tool_name: Final = config.get("search_tool_name", None)
        max_agentic_loops: Final = config.get("max_agentic_loops", None)

        # Convert string provider names to LlmProviders enum values
        enabled_providers: list[LlmProviders | str] | None = None
        if enabled_providers_str is not None:
            enabled_providers = []
            for provider in enabled_providers_str:
                try:
                    # Try to convert string to LlmProviders enum
                    provider_enum = LlmProviders(provider)
                    enabled_providers.append(provider_enum)
                except ValueError:
                    # If conversion fails, keep as string
                    enabled_providers.append(provider)

        return cls(
            enabled_providers=enabled_providers,
            search_tool_name=search_tool_name,
            max_agentic_loops=max_agentic_loops,
        )

    @staticmethod
    def _tool_name(tool: Mapping[str, object]) -> object:
        """Effective tool name, handling OpenAI ``function`` wrapper shape."""
        fn: Final = str_keyed_mapping(tool.get("function"))
        if tool.get("type") == "function" and fn is not None:
            return fn.get("name")
        return tool.get("name")

    @classmethod
    def _sync_forced_tool_choice(cls, tool_choice: object, converted_tools: Sequence[Mapping[str, object]]) -> object:
        """Repoint a forced ``tool_choice`` at ``litellm_web_search`` when it
        names a web-search tool that was just converted away.

        Native clients (e.g. Claude Code) force the search tool via
        ``tool_choice={"type": "tool", "name": "web_search"}``. Since the tool
        definition gets renamed to ``litellm_web_search``, an unrewritten
        ``tool_choice`` points at a tool that no longer exists, which Anthropic
        rejects with "Tool 'web_search' not found in provided tools".
        """
        if not isinstance(tool_choice, dict) or tool_choice.get("type") != "tool":
            return tool_choice
        converted_names: Final = {cls._tool_name(t) for t in converted_tools}
        if tool_choice.get("name") in converted_names:
            return tool_choice
        return {**tool_choice, "name": LITELLM_WEB_SEARCH_TOOL_NAME}

    async def async_pre_request_hook(self, model: str, messages: list[dict], kwargs: dict) -> dict | None:
        """
        Pre-request hook to convert native web search tools to LiteLLM standard.

        This hook is called before the API request is made, allowing us to:
        1. Detect native web search tools (web_search_20250305, etc.)
        2. Convert them to LiteLLM standard format (litellm_web_search)
        3. Convert stream=True to stream=False for interception

        This prevents providers like Bedrock from trying to execute web search
        natively (which fails), and ensures our agentic loop can intercept tool_use.

        Returns:
            Modified kwargs dict with converted tools, or None if no modifications needed
        """
        # Check if this request is for an enabled provider
        litellm_params: Final = _STR_KEYED_MAPPING.validate_python(kwargs.get("litellm_params") or {})
        raw_provider: Final = litellm_params.get("custom_llm_provider")
        custom_llm_provider: Final = raw_provider if isinstance(raw_provider, str) else ""

        verbose_logger.debug(
            "WebSearchInterception: Pre-request hook called - custom_llm_provider=%s - enabled_providers=%s",
            custom_llm_provider,
            self.enabled_providers,
        )

        if not self._intercepts(custom_llm_provider):
            verbose_logger.debug(
                "WebSearchInterception: Skipping - provider %s not in %s", custom_llm_provider, self.enabled_providers
            )
            return None

        # Check if request has tools
        tools: Final = kwargs.get("tools")
        if not tools:
            return None

        # Check if any tool is a web search tool
        has_websearch: Final = any(is_web_search_tool(t) for t in tools)
        if not has_websearch:
            return None

        verbose_logger.debug("WebSearchInterception: Pre-request hook triggered for provider=%s", custom_llm_provider)

        deployment_max_agentic_loops: Final = kwargs.get("max_agentic_loops")
        if self.max_agentic_loops is not None and deployment_max_agentic_loops is None:
            kwargs["max_agentic_loops"] = self.max_agentic_loops  # rebind-ok: this hook returns the kwargs it edits

        # If the client sent an Anthropic-native web_search_* tool, mark the
        # request so the agentic loop emits native web_search_tool_result
        # blocks in the final response (for citations panels, etc.). The flag
        # is read by async_build_agentic_loop_plan; the leading underscore
        # prefix ensures it is stripped before the follow-up call kwargs.
        if any(is_anthropic_native_web_search_tool(t) for t in tools):
            kwargs[WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY] = True
        requested_tools: Final[_RequestToolsView] = {"tools": tools}
        domain_filter: Final = _web_search_domain_filter(requested_tools["tools"])
        if domain_filter is not None:
            kwargs[WEBSEARCH_DOMAIN_FILTER_KEY] = domain_filter  # rebind-ok: this hook returns the kwargs it edits

        # Convert native web search tools to LiteLLM standard
        converted_tools: Final[list[dict[str, object]]] = []
        for tool in tools:
            if is_web_search_tool(tool):
                standard_tool = get_litellm_web_search_tool()
                converted_tools.append(standard_tool)
                verbose_logger.debug(
                    "WebSearchInterception: Converted %s (type=%s) to %s",
                    tool.get("name", "unknown"),
                    tool.get("type", "none"),
                    LITELLM_WEB_SEARCH_TOOL_NAME,
                )
            else:
                converted_tools.append(tool)

        kwargs["tools"] = converted_tools
        verbose_logger.debug(
            "WebSearchInterception: Tools after conversion: %s", [t.get("name") for t in converted_tools]
        )

        if "tool_choice" in kwargs:
            kwargs["tool_choice"] = self._sync_forced_tool_choice(kwargs.get("tool_choice"), converted_tools)

        if kwargs.get("stream") and not _uses_native_messages_streaming(
            model=model,
            kwargs=kwargs,  # pyright: ignore[reportUnknownArgumentType]  # async_pre_request_hook receives untyped dict kwargs
            call_type=CallTypes.anthropic_messages,
            custom_llm_provider=custom_llm_provider,
        ):
            verbose_logger.debug("WebSearchInterception: Converting stream=True to stream=False")
            kwargs["stream"] = False
            kwargs[WEBSEARCH_CONVERTED_STREAM_KEY] = True
            if "stream_options" in kwargs:
                kwargs[WEBSEARCH_STREAM_OPTIONS_KEY] = kwargs["stream_options"]
                del kwargs["stream_options"]

        return kwargs

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        if kwargs.get("_agentic_loop_api_surface") == CHAT_COMPLETION_AGENTIC_SURFACE:
            return await self.async_should_run_chat_completion_agentic_loop(
                response=response,
                model=model,
                messages=messages,
                tools=tools,
                stream=stream,
                custom_llm_provider=custom_llm_provider,
                kwargs=kwargs,
            )

        if kwargs.get("_agentic_loop_api_surface") == RESPONSES_AGENTIC_SURFACE:
            return await self.async_should_run_responses_agentic_loop(
                response=response,
                model=model,
                messages=messages,
                tools=tools,
                stream=stream,
                custom_llm_provider=custom_llm_provider,
                kwargs=kwargs,
            )

        verbose_logger.debug("WebSearchInterception: Hook called! provider=%s, stream=%s", custom_llm_provider, stream)
        verbose_logger.debug("WebSearchInterception: Response type: %s", type(response))

        # Check if provider should be intercepted
        # Note: custom_llm_provider is already normalized by get_llm_provider()
        # (e.g., "bedrock/invoke/..." -> "bedrock")
        if not self._intercepts(custom_llm_provider):
            verbose_logger.debug(
                "WebSearchInterception: Skipping provider %s (not in enabled list: %s)",
                custom_llm_provider,
                self.enabled_providers,
            )
            return False, {}

        # Check if tools include any web search tool (LiteLLM standard or native)
        has_websearch_tool: Final = any(is_web_search_tool(t) for t in (tools or []))
        if not has_websearch_tool and not self._is_capped_call(
            custom_llm_provider, kwargs, self.max_agentic_loops, CallTypes.anthropic_messages.value
        ):
            verbose_logger.debug("WebSearchInterception: No web search tool in request")
            return False, {}

        # Detect WebSearch tool_use in response (Anthropic format)
        should_intercept, tool_calls = WebSearchTransformation.transform_request(
            response=response,
            stream=stream,
            response_format="anthropic",
        )

        if not should_intercept:
            verbose_logger.debug("WebSearchInterception: No WebSearch tool_use detected in response")
            return False, {}

        verbose_logger.debug(
            "WebSearchInterception: Detected %s WebSearch tool call(s), executing agentic loop", len(tool_calls)
        )

        # Extract thinking blocks from response content.
        # When extended thinking is enabled, the model response includes
        # thinking/redacted_thinking blocks that must be preserved and
        # prepended to the follow-up assistant message.
        thinking_blocks: Final[list[dict]] = []
        if isinstance(response, dict):
            content = response.get("content", [])
        else:
            content = getattr(response, "content", []) or []

        for block in content:
            if isinstance(block, dict):
                block_type = block.get("type")
            else:
                block_type = getattr(block, "type", None)

            if block_type in ("thinking", "redacted_thinking"):
                if isinstance(block, dict):
                    thinking_blocks.append(block)
                else:
                    # Convert object to dict using getattr, matching the
                    # pattern in _detect_from_non_streaming_response
                    thinking_block_dict: dict = {"type": block_type}
                    if block_type == "thinking":
                        thinking_block_dict["thinking"] = getattr(block, "thinking", "")
                        thinking_block_dict["signature"] = getattr(block, "signature", "")
                    else:  # redacted_thinking
                        thinking_block_dict["data"] = getattr(block, "data", "")
                    thinking_blocks.append(thinking_block_dict)

        if thinking_blocks:
            verbose_logger.debug(
                "WebSearchInterception: Extracted %s thinking block(s) from response", len(thinking_blocks)
            )

        # Return tools dict with tool calls and thinking blocks
        tools_dict: Final[dict[str, object]] = {
            "tool_calls": tool_calls,
            "tool_type": "websearch",
            "provider": custom_llm_provider,
            "response_format": "anthropic",
            "thinking_blocks": thinking_blocks,
        }
        return True, tools_dict

    async def async_should_run_chat_completion_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        """
        Check if WebSearch tool interception is needed for Chat Completions API.

        Similar to async_should_run_agentic_loop but for OpenAI-style chat completions.
        """

        verbose_logger.debug(
            "WebSearchInterception: Chat completion hook called! provider=%s, stream=%s", custom_llm_provider, stream
        )
        verbose_logger.debug("WebSearchInterception: Response type: %s", type(response))

        # Check if provider should be intercepted
        if not self._intercepts(custom_llm_provider):
            verbose_logger.debug(
                "WebSearchInterception: Skipping provider %s (not in enabled list: %s)",
                custom_llm_provider,
                self.enabled_providers,
            )
            return False, {}

        # Check if tools include any web search tool (strict check for chat completions)
        has_websearch_tool: Final = any(is_web_search_tool_chat_completion(t) for t in (tools or []))
        if not has_websearch_tool and not self._is_capped_call(
            custom_llm_provider, kwargs, None, CHAT_COMPLETION_AGENTIC_SURFACE
        ):
            verbose_logger.debug("WebSearchInterception: No litellm_web_search tool in request")
            return False, {}

        # Detect WebSearch tool_calls in response (OpenAI format)
        should_intercept, tool_calls = WebSearchTransformation.transform_request(
            response=response,
            stream=stream,
            response_format="openai",
        )

        if not should_intercept:
            verbose_logger.debug("WebSearchInterception: No WebSearch tool_calls detected in response")
            return False, {}

        verbose_logger.debug(
            "WebSearchInterception: Detected %s WebSearch tool call(s), executing agentic loop", len(tool_calls)
        )

        # Return tools dict with tool calls
        tools_dict: Final[dict[str, object]] = {
            "tool_calls": tool_calls,
            "tool_type": "websearch",
            "provider": custom_llm_provider,
            "response_format": "openai",
        }
        return True, tools_dict

    async def async_should_run_responses_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        """Check if WebSearch interception is needed for the Responses API."""
        verbose_logger.debug(
            "WebSearchInterception: Responses hook called! provider=%s, stream=%s", custom_llm_provider, stream
        )

        if not self._intercepts(custom_llm_provider):
            verbose_logger.debug(
                "WebSearchInterception: Skipping provider %s (not in enabled list: %s)",
                custom_llm_provider,
                self.enabled_providers,
            )
            return False, {}

        has_websearch_tool: Final = any(is_web_search_tool_responses(t) for t in (tools or []))
        if not has_websearch_tool and not self._is_capped_call(
            custom_llm_provider, kwargs, None, RESPONSES_AGENTIC_SURFACE
        ):
            verbose_logger.debug("WebSearchInterception: No litellm_web_search tool in responses request")
            return False, {}

        should_intercept, tool_calls = WebSearchTransformation.transform_request(
            response=response,
            stream=stream,
            response_format="responses",
        )

        if not should_intercept:
            verbose_logger.debug("WebSearchInterception: No WebSearch function_call detected in responses output")
            return False, {}

        verbose_logger.debug(
            "WebSearchInterception: Detected %s WebSearch function_call(s), executing agentic loop", len(tool_calls)
        )

        tools_dict: Final[dict[str, object]] = {
            "tool_calls": tool_calls,
            "tool_type": "websearch",
            "provider": custom_llm_provider,
            "response_format": "responses",
        }
        return True, tools_dict

    async def async_run_agentic_loop(
        self,
        tools: dict,
        model: str,
        messages: list[dict],
        response: object,
        anthropic_messages_provider_config: "BaseAnthropicMessagesConfig | None",
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> "AnthropicMessagesResponse | AsyncIterator[object]":
        """
        Execute agentic loop with WebSearch execution for Anthropic Messages API.

        This is the legacy method for Anthropic-style responses.
        """

        tool_calls: Final = tools["tool_calls"]
        thinking_blocks: Final = tools.get("thinking_blocks", [])

        verbose_logger.debug("WebSearchInterception: Executing agentic loop for %s search(es)", len(tool_calls))

        return await self._execute_agentic_loop(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            thinking_blocks=thinking_blocks,
            anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
            logging_obj=logging_obj,
            stream=stream,
            kwargs=kwargs,
        )

    async def async_build_agentic_loop_plan(
        self,
        tools: dict[str, Any],
        model: str,
        messages: list[dict],
        response: object,
        anthropic_messages_provider_config: "BaseAnthropicMessagesConfig | None",
        anthropic_messages_optional_request_params: dict[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: dict[str, object],
    ) -> AgenticLoopPlan:
        if kwargs.get("_agentic_loop_api_surface") == CHAT_COMPLETION_AGENTIC_SURFACE:
            return await self.async_build_chat_completion_agentic_loop_plan(
                tools=tools,
                model=model,
                messages=messages,
                response=response,
                optional_params=anthropic_messages_optional_request_params,
                logging_obj=logging_obj,
                stream=stream,
                kwargs=kwargs,
            )

        if kwargs.get("_agentic_loop_api_surface") == RESPONSES_AGENTIC_SURFACE:
            return await self.async_build_responses_agentic_loop_plan(
                tools=tools,
                model=model,
                messages=messages,
                response=response,
                optional_params=anthropic_messages_optional_request_params,
                logging_obj=logging_obj,
                stream=stream,
                kwargs=kwargs,
            )

        tool_calls: Final = tools["tool_calls"]
        thinking_blocks: Final = tools.get("thinking_blocks", [])
        request_patch, search_outcomes = await self._build_anthropic_request_patch(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            thinking_blocks=thinking_blocks,
            anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
            logging_obj=logging_obj,
            kwargs=kwargs,
        )

        metadata: Final[dict[str, object]] = {
            "tool_type": "websearch",
            "response_format": "anthropic",
        }

        # If the client request originally carried a native web_search_* tool,
        # pre-build the Anthropic-native ``web_search_tool_result`` blocks now
        # (while we still have the structured SearchResponse list) and stash
        # them on plan metadata for the post-hook to inject.
        if not kwargs.get(WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY):
            return AgenticLoopPlan(run_agentic_loop=True, request_patch=request_patch, metadata=metadata)

        metadata[WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY] = self._build_native_result_blocks(
            tool_calls=tool_calls,
            search_outcomes=search_outcomes,
        )
        every_search_failed: Final = bool(search_outcomes) and all(
            isinstance(outcome, SearchFailed) for outcome in search_outcomes
        )
        if every_search_failed:
            return AgenticLoopPlan(
                run_agentic_loop=False, terminate=True, stop_reason="web_search_failed", metadata=metadata
            )
        return AgenticLoopPlan(run_agentic_loop=True, request_patch=request_patch, metadata=metadata)

    async def async_post_agentic_loop_response_hook(
        self,
        response: object,
        plan: AgenticLoopPlan,
        kwargs: Mapping[str, object],
    ) -> object:
        """
        Inject Anthropic-native ``web_search_tool_result`` blocks into the
        final response when the originating client used a native
        ``web_search_*`` tool.

        See ``WebSearchTransformation.build_web_search_tool_result_block`` for
        the block shape. The blocks are prepended to ``response.content`` so
        Anthropic-native clients (Claude Desktop, the Anthropic SDK) can
        render citations / sources alongside the model's textual reply.
        """
        metadata_view: Final[_PlanMetadataView] = {
            "websearch_native_blocks": plan.metadata.get(WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY)
        }
        native_blocks: Final = metadata_view["websearch_native_blocks"]
        if not native_blocks:
            return response
        if isinstance(response, AsyncIterator):
            from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import (
                prepend_blocks_to_anthropic_stream,
            )

            async_stream: Final[AsyncIterator[object]] = response  # pyright: ignore[reportUnknownVariableType]  # AsyncIterator element type is narrowed at runtime in prepend_blocks_to_anthropic_stream
            return prepend_blocks_to_anthropic_stream(async_stream, native_blocks)
        return self._inject_native_blocks(
            response,
            native_blocks,
            append=bool(plan.terminate and kwargs.get("stream")),
        )

    @staticmethod
    def _build_native_result_blocks(
        tool_calls: list[dict[str, object]],
        search_outcomes: Sequence[SearchOutcome],
    ) -> tuple[Mapping[str, object], ...]:
        """
        Build a ``server_tool_use`` + ``web_search_tool_result`` pair per tool_call.

        The pair is what Anthropic's spec requires: a bare result block, or one
        keyed by the model's ``toolu_...`` id instead of a ``srvtoolu_...`` one,
        is rejected on replay ("String should match pattern '^srvtoolu_'") and
        leaves native clients without a search to attach the sources to.
        """
        return tuple(
            block
            for tool_call, outcome in zip(tool_calls, search_outcomes, strict=True)
            for block in WebSearchInterceptionLogger._native_result_pair(
                query=WebSearchInterceptionLogger._tool_call_query(tool_call),
                outcome=outcome,
            )
        )

    @staticmethod
    def _tool_call_query(tool_call: Mapping[str, object]) -> str:
        tool_input: Final = tool_call.get("input")
        if not isinstance(tool_input, Mapping):
            return ""
        query: Final = tool_input.get("query")
        return query if isinstance(query, str) else ""

    @staticmethod
    def _native_result_pair(
        query: str,
        outcome: SearchOutcome,
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        tool_use_id: Final = f"srvtoolu_{uuid.uuid4().hex}"
        return (
            AnthropicServerToolUseBlock(id=tool_use_id, input=AnthropicSearchQuery(query=query)).model_dump(),
            WebSearchTransformation.build_web_search_outcome_block(tool_use_id=tool_use_id, outcome=outcome),
        )

    @staticmethod
    def _inject_native_blocks(
        response: _ResponseT,
        native_blocks: Sequence[Mapping[str, object]],
        *,
        append: bool = False,
    ) -> _ResponseT:
        """Inject native blocks into response content, dict or object form."""
        if not native_blocks:
            return response
        if isinstance(response, dict):
            existing = response.get(_RESPONSE_CONTENT_FIELD) or []
            response[_RESPONSE_CONTENT_FIELD] = (
                list(existing) + list(native_blocks) if append else list(native_blocks) + list(existing)  # pyright: ignore[reportUnknownArgumentType]  # untyped response content list
            )
            return response
        existing = getattr(response, _RESPONSE_CONTENT_FIELD, None) or []
        try:
            setattr(
                response,
                _RESPONSE_CONTENT_FIELD,
                list(existing) + list(native_blocks) if append else list(native_blocks) + list(existing),  # pyright: ignore[reportUnknownArgumentType]  # untyped response content list
            )
        except (AttributeError, TypeError):
            # Object refused write — fall through and leave the response
            # untouched rather than crash the request.
            verbose_logger.debug(
                "WebSearchInterception: could not inject native blocks into response of type %s",
                type(response).__name__,
            )
        return response

    async def async_run_chat_completion_agentic_loop(
        self,
        tools: dict,
        model: str,
        messages: list[dict],
        response: object,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> "ModelResponse | CustomStreamWrapper":
        """
        Execute agentic loop with WebSearch execution for Chat Completions API.

        Similar to async_run_agentic_loop but for OpenAI-style chat completions.
        """

        tool_calls: Final = tools["tool_calls"]
        response_format: Final = tools.get("response_format", "openai")

        verbose_logger.debug(
            "WebSearchInterception: Executing chat completion agentic loop for %s search(es)", len(tool_calls)
        )

        return await self._execute_chat_completion_agentic_loop(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            optional_params=optional_params,
            logging_obj=logging_obj,
            stream=stream,
            kwargs=kwargs,
            response_format=response_format,
        )

    async def async_build_chat_completion_agentic_loop_plan(
        self,
        tools: dict,
        model: str,
        messages: list[dict],
        response: object,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        tool_calls: Final = tools["tool_calls"]
        response_format: Final = tools.get("response_format", "openai")
        request_patch: Final = await self._build_chat_completion_request_patch(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            optional_params=optional_params,
            kwargs=kwargs,
            logging_obj=logging_obj,
            response_format=response_format,
        )
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=request_patch,
            metadata={"tool_type": "websearch", "response_format": response_format},
        )

    async def async_build_responses_agentic_loop_plan(
        self,
        tools: dict,
        model: str,
        messages: list[dict],
        response: object,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        tool_calls: Final = tools["tool_calls"]
        request_patch: Final = await self._build_responses_request_patch(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            optional_params=optional_params,
            kwargs=kwargs,
            logging_obj=logging_obj,
        )
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=request_patch,
            metadata={"tool_type": "websearch", "response_format": "responses"},
        )

    async def _build_responses_request_patch(
        self,
        model: str,
        messages: str | list[dict],
        tool_calls: list[dict[str, object]],
        optional_params: Mapping[str, object],
        kwargs: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
    ) -> AgenticLoopRequestPatch:
        """Execute litellm.asearch() and build a Responses API rerun patch."""
        call_kwargs: Final = _STR_KEYED_MAPPING.validate_python(kwargs)
        capped: Final = self._is_capped_call(
            call_kwargs.get("custom_llm_provider"), call_kwargs, None, RESPONSES_AGENTIC_SURFACE
        )
        search_outcomes: Final = await self._search_outcomes(tool_calls, kwargs, capped)
        search_texts: Final = [WebSearchTransformation.search_outcome_text(outcome) for outcome in search_outcomes]

        followup_items: Final = [
            item
            for tool_call, search_text in zip(tool_calls, search_texts)
            for item in (
                {
                    "type": "function_call",
                    "call_id": tool_call.get("call_id"),
                    "name": LITELLM_WEB_SEARCH_TOOL_NAME,
                    "arguments": tool_call.get("arguments", ""),
                },
                {
                    "type": "function_call_output",
                    "call_id": tool_call.get("call_id"),
                    "output": search_text,
                },
            )
        ]

        input_list: Final = self._normalize_responses_input(messages) + followup_items

        tools_param: Final = optional_params.get("tools")
        optional_params_clean: Final = {
            **{
                k: v
                for k, v in optional_params.items()
                if k
                not in {"tools", "tool_choice", "stream", "model_alias_map", "stream_response", "custom_prompt_dict"}
            },
            **_responses_tool_choice_once_a_search_ran(_OPTIONAL_PARAMS.validate_python(optional_params)),
        }

        kwargs_for_followup: Final = {
            k: v
            for k, v in kwargs.items()
            if not k.startswith("_websearch_interception")
            and k
            not in {
                "_agentic_loop_api_surface",
                "litellm_logging_obj",
                "acompletion",
                "custom_llm_provider",
                "model_alias_map",
            }
        }

        full_model_name: Final = _caller_model(model, logging_obj, kwargs)

        verbose_logger.debug(
            "WebSearchInterception: Built responses request patch model=%s input_items=%d searches=%d",
            full_model_name,
            len(input_list),
            len(search_texts),
        )

        return AgenticLoopRequestPatch(
            model=full_model_name,
            messages=input_list,
            tools=tools_param if isinstance(tools_param, list) and not capped else None,
            optional_params=(
                {
                    **optional_params_clean,
                    **self._final_followup_tool_params(
                        tools_param,
                        optional_params.get("tool_choice"),
                        is_web_search_tool_responses,
                        "none",
                        "auto",
                        _accepts_tool_choice_none(full_model_name, call_kwargs.get("custom_llm_provider")),
                    ),
                }
                if capped
                else optional_params_clean
            ),
            kwargs=kwargs_for_followup,
        )

    @staticmethod
    def _normalize_responses_input(messages: str | list[dict]) -> list[dict[str, object]]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        if isinstance(messages, list):
            return list(messages)
        return []

    @staticmethod
    def _resolve_max_tokens(
        optional_params: dict,
        kwargs: dict[str, object],
    ) -> int:
        """Extract max_tokens and validate against thinking.budget_tokens.

        Anthropic API requires ``max_tokens > thinking.budget_tokens``.
        If the constraint is violated, auto-adjust to ``budget_tokens + 1024``.
        """
        max_tokens: int = optional_params.get(
            "max_tokens",
            kwargs.get("max_tokens", 1024),
        )
        thinking_param: Final = optional_params.get("thinking")
        if thinking_param and isinstance(thinking_param, dict):
            budget_tokens: Final = thinking_param.get("budget_tokens")
            if (
                budget_tokens is not None
                and isinstance(budget_tokens, (int, float))
                and math.isfinite(budget_tokens)
                and budget_tokens > 0
            ):
                if max_tokens <= budget_tokens:
                    adjusted: Final = math.ceil(budget_tokens) + 1024
                    verbose_logger.debug(
                        "WebSearchInterception: max_tokens=%s <= thinking.budget_tokens=%s, "
                        "adjusting to %s to satisfy Anthropic API constraint",
                        max_tokens,
                        budget_tokens,
                        adjusted,
                    )
                    max_tokens = adjusted
        return max_tokens

    @staticmethod
    def _prepare_followup_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
        """Build kwargs for the follow-up call, excluding internal keys.

        ``litellm_logging_obj`` MUST be excluded so the follow-up call creates
        its own ``Logging`` instance via ``function_setup``.  Reusing the
        initial call's logging object triggers the dedup flag
        (``has_logged_async_success``) which silently prevents the initial
        call's spend from being recorded — the root cause of the
        SpendLog / AWS billing mismatch.
        """
        _internal_keys: Final = {"litellm_logging_obj"}
        return {
            k: v for k, v in kwargs.items() if not k.startswith("_websearch_interception") and k not in _internal_keys
        }

    async def _execute_agentic_loop(
        self,
        model: str,
        messages: list[dict[str, object]],
        tool_calls: list[dict[str, object]],
        thinking_blocks: list[dict[str, object]],
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> "AnthropicMessagesResponse | AsyncIterator[object]":
        """Legacy path: execute search + build patch + run follow-up call."""
        request_patch, search_outcomes = await self._build_anthropic_request_patch(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            thinking_blocks=thinking_blocks,
            anthropic_messages_optional_request_params=dict[str, object](anthropic_messages_optional_request_params),
            logging_obj=logging_obj,
            kwargs=dict[str, object](kwargs),
        )
        if request_patch.messages is None:
            raise ValueError("WebSearchInterception: missing follow-up messages")

        optional_params: Final = dict(anthropic_messages_optional_request_params)
        optional_params.update(request_patch.optional_params)
        max_tokens = request_patch.max_tokens
        if max_tokens is None:
            max_tokens = cast(int | None, optional_params.pop("max_tokens", None))
        else:
            optional_params.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = cast(int, kwargs.get("max_tokens", 1024))

        patch_kwargs: Final = dict[str, object](request_patch.kwargs)
        response: AnthropicMessagesResponse | AsyncIterator[object] = await anthropic_messages.acreate(
            max_tokens=max_tokens,
            messages=[dict(message) for message in request_patch.messages],
            model=request_patch.model or model,
            **_NO_ACREATE_NAMED,
            **optional_params,
            **patch_kwargs,
        )

        # Legacy path: the new path goes through the typed plan + core
        # dispatcher which runs the post-hook automatically. Mirror the
        # native-block injection here so both paths behave identically.
        if kwargs.get(WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY):
            native_blocks: Final = self._build_native_result_blocks(
                tool_calls=tool_calls,
                search_outcomes=search_outcomes,
            )
            response = self._inject_native_blocks(response, native_blocks)

        return response

    async def _build_anthropic_request_patch(
        self,
        model: str,
        messages: list[dict[str, object]],
        tool_calls: list[dict[str, object]],
        thinking_blocks: list[dict[str, object]],
        anthropic_messages_optional_request_params: dict[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        kwargs: dict[str, object],
    ) -> tuple[AgenticLoopRequestPatch, tuple[SearchOutcome, ...]]:
        """
        Execute litellm.search() and build follow-up request patch.
        """
        call_kwargs: Final = _STR_KEYED_MAPPING.validate_python(kwargs)
        capped: Final = self._is_capped_call(
            call_kwargs.get("custom_llm_provider"),
            call_kwargs,
            self.max_agentic_loops,
            CallTypes.anthropic_messages.value,
        )
        search_outcomes: Final = await self._search_outcomes(tool_calls, kwargs, capped)
        final_search_results: Final = tuple(
            WebSearchTransformation.search_outcome_text(outcome) for outcome in search_outcomes
        )

        # Build assistant and user messages using transformation
        assistant_message, user_message = WebSearchTransformation.transform_response(
            tool_calls=tool_calls,
            search_results=final_search_results,
            thinking_blocks=thinking_blocks,
        )

        follow_up_messages: Final = messages + [assistant_message, cast(dict, user_message)]

        # Correlation context for structured logging
        _call_id: Final = getattr(logging_obj, "litellm_call_id", None) or kwargs.get("litellm_call_id", "unknown")

        full_model_name = model  # safe default before try block

        max_tokens: Final = self._resolve_max_tokens(anthropic_messages_optional_request_params, kwargs)

        verbose_logger.debug("WebSearchInterception: Using max_tokens=%s for follow-up request", max_tokens)

        optional_params_without_max_tokens: Final = {
            k: v for k, v in anthropic_messages_optional_request_params.items() if k != "max_tokens"
        }
        kwargs_for_followup: Final = self._prepare_followup_kwargs(kwargs)

        if logging_obj is not None:
            agentic_view: Final[_AgenticLoopParamsView] = {
                "agentic_loop_params": logging_obj.model_call_details.get("agentic_loop_params", {})
            }
            full_model_name = agentic_view["agentic_loop_params"].get("model", model)
        verbose_logger.debug(
            "WebSearchInterception: Built anthropic request patch [call_id=%s model=%s messages=%d searches=%d]",
            _call_id,
            full_model_name,
            len(follow_up_messages),
            len(final_search_results),
        )
        anthropic_params: Final = _STR_KEYED_MAPPING.validate_python(optional_params_without_max_tokens)
        patch: Final = AgenticLoopRequestPatch(
            model=full_model_name,
            messages=follow_up_messages,
            max_tokens=max_tokens,
            optional_params=(
                {
                    **optional_params_without_max_tokens,
                    **self._final_followup_tool_params(
                        anthropic_params.get("tools"),
                        anthropic_params.get("tool_choice"),
                        is_web_search_tool,
                        {"type": "none"},
                        {"type": "auto"},
                        _accepts_tool_choice_none(full_model_name, call_kwargs.get("custom_llm_provider")),
                    ),
                }
                if capped
                else {
                    **optional_params_without_max_tokens,
                    **(
                        {
                            "tool_choice": _tool_choice_once_a_search_ran(
                                anthropic_params.get("tools"), anthropic_params["tool_choice"], is_web_search_tool
                            )
                        }
                        if "tool_choice" in anthropic_params
                        else {}
                    ),
                }
            ),
            kwargs=kwargs_for_followup,
        )
        return patch, search_outcomes

    async def _search_outcomes(
        self, tool_calls: Sequence[Mapping[str, object]], kwargs: Mapping[str, object], capped: bool
    ) -> tuple[SearchOutcome, ...]:
        if capped:
            return tuple(_SEARCH_LIMIT_REACHED for _ in tool_calls)
        search_results: Final = await asyncio.gather(
            *(self._search_tool_input(tool_call.get("input"), kwargs) for tool_call in tool_calls),
            return_exceptions=True,
        )
        return tuple(WebSearchTransformation.search_outcome(result) for result in search_results)

    async def _search_tool_input(
        self, tool_input: object, kwargs: Mapping[str, object]
    ) -> tuple[str, SearchResponse | None]:
        query: Final = (
            _STR_KEYED_MAPPING.validate_python(tool_input).get("query") if isinstance(tool_input, Mapping) else None
        )
        if not isinstance(query, str) or not query:
            return await self._create_empty_search_result()
        return await self._execute_search(query, kwargs=kwargs, rich=self._rich_search_input(tool_input))

    async def _short_circuit_search_outcome(self, query: str, kwargs: Mapping[str, object] | None) -> SearchOutcome:
        try:
            result: Final = (
                await self._execute_search(query)
                if kwargs is None
                else await self._execute_search(query, kwargs=kwargs)
            )
        except Exception as e:
            return WebSearchTransformation.search_outcome(e)
        return WebSearchTransformation.search_outcome(result)

    @staticmethod
    def _rich_search_input(tool_input: object) -> RichWebSearchInput | None:
        """
        Extract the optional objective/search_queries pair from a tool input.

        Returns None when the input carries neither, so callers can pass the
        result straight through as ``_execute_search``'s ``rich`` argument.
        """
        if not isinstance(tool_input, Mapping):
            return None
        objective = tool_input.get("objective")
        valid_objective = objective if isinstance(objective, str) and objective.strip() else None
        raw_queries = tool_input.get("search_queries")
        valid_queries: list[str] | None = None  # mutable-ok: matches litellm.asearch's list[str] query parameter
        if isinstance(raw_queries, Sequence) and not isinstance(raw_queries, str):
            queries = [q for q in raw_queries if isinstance(q, str) and q.strip()]
            if queries:
                # Providers cap multi-query requests (Parallel drops queries
                # past the fifth); trim here so nothing is silently ignored.
                valid_queries = queries[:5]
        if valid_objective is not None and valid_queries is not None:
            return {"objective": valid_objective, "search_queries": valid_queries}
        if valid_objective is not None:
            return {"objective": valid_objective}
        if valid_queries is not None:
            return {"search_queries": valid_queries}
        return None

    @staticmethod
    def _search_provider_config(search_provider: str | None) -> BaseSearchConfig | None:
        if not search_provider:
            return None
        try:
            from litellm.utils import ProviderConfigManager
        except ImportError:
            return None
        # SearchProviders is a str enum, so an unknown provider string simply
        # misses the config map and returns None rather than raising.
        return ProviderConfigManager.get_provider_search_config(search_provider)  # pyright: ignore[reportArgumentType] -- SearchProviders is a str enum, so the router's provider string hashes to the matching member; unknown strings miss the map and yield None

    @classmethod
    def _provider_supports_rich_search(cls, search_provider: str | None) -> bool:
        """Whether the provider's search config accepts objective + multi-query input."""
        config: Final = cls._search_provider_config(search_provider)
        return config is not None and config.supports_rich_search_input()

    @classmethod
    def _provider_domain_filter(
        cls,
        search_provider: str | None,
        configured_search_kwargs: Mapping[str, object],
        domains: WebSearchDomainFilter | None,
    ) -> list[str] | None:  # mutable-ok: passed to litellm.asearch's list[str] search_domain_filter
        """
        The client's ``allowed_domains`` hosts to send as ``search_domain_filter``, or None.

        Only sent when the search tool config sets no domain filter of its own (the
        operator's filter must never be replaced) and the provider applies every
        entry; results are filtered by URL afterwards either way.
        """
        if domains is None or not domains.allowed:
            return None
        config: Final = cls._search_provider_config(search_provider)
        if config is None or not config.domain_filter_params().isdisjoint(configured_search_kwargs):
            return None
        hosts: Final = list(dict.fromkeys(host for host in map(domain_host, domains.allowed) if host))
        max_entries: Final = config.max_search_domain_filter_entries()
        return hosts if hosts and (max_entries is None or len(hosts) <= max_entries) else None

    async def _execute_search(
        self,
        query: str,
        kwargs: Mapping[str, object] | None = None,
        rich: RichWebSearchInput | None = None,
    ) -> tuple[str, SearchResponse | None]:
        """
        Execute a single web search using router's search tools.

        Returns both the formatted text (fed back to the model in the follow-up
        call) and the structured ``SearchResponse`` (preserved so callers can
        build Anthropic-native ``web_search_tool_result`` blocks for clients
        that requested a native ``web_search_*`` tool). The structured value
        is None on the failure path so callers can still emit an empty result
        block rather than dropping the search entirely.
        """
        try:
            # Import router from proxy_server
            try:
                from litellm.proxy.proxy_server import llm_router
            except ImportError:
                verbose_logger.debug(
                    "WebSearchInterception: Could not import llm_router from proxy_server, "
                    "falling back to direct litellm.asearch() with perplexity"
                )
                llm_router = None

            search_tool: Final = self._select_search_tool_from_router(llm_router=llm_router)
            if search_tool is not None:
                await self._authorize_search_tool(search_tool=search_tool, kwargs=kwargs)
            try:
                result: Final = await self._search_with_tool(search_tool, query, kwargs, rich)
            except Exception as primary_error:
                fallback_result: Final = await self._search_with_fallback_tools(
                    self._fallback_search_tools(llm_router, search_tool), query, kwargs, rich
                )
                if fallback_result is None:
                    raise
                verbose_logger.warning(
                    "WebSearchInterception: search tool '%s' failed (%s), a fallback search tool answered",
                    self._selected_search_tool_name(search_tool=search_tool),
                    primary_error,
                )
                return WebSearchTransformation.format_search_response(fallback_result), fallback_result

            search_result_text: Final = WebSearchTransformation.format_search_response(result)

            verbose_logger.debug(
                "WebSearchInterception: Search completed for '%s', got %s chars", query, len(search_result_text)
            )
            return search_result_text, result
        except Exception as e:
            verbose_logger.error("WebSearchInterception: Search failed for '%s': %s", query, e)
            raise

    @staticmethod
    def _fallback_search_tools(
        llm_router: "Router | None", search_tool: "_SearchToolConfig | None"
    ) -> "tuple[_SearchToolConfig, ...]":
        """The search tools ``router_settings.fallbacks`` lists for ``search_tool``, in order, as /v1/search tries them."""
        failed_tool_name: Final = WebSearchInterceptionLogger._selected_search_tool_name(search_tool=search_tool)
        if llm_router is None or failed_tool_name is None:
            return ()
        settings: Final = llm_router.settings()
        targets: Final = fallback_chain(settings.fallbacks or [], failed_tool_name)[0] or ()  # pyright: ignore[reportUnknownMemberType, reportArgumentType]  # RouterSettings.fallbacks is annotated as a bare list
        tools_by_name: Final = {
            name: tool
            for tool in reversed(tuple(settings.search_tools or ()))
            if (name := tool.get("search_tool_name")) and name != failed_tool_name
        }
        listed_tools: Final = (
            tools_by_name[name] for name in map(fallback_target_name, targets) if name in tools_by_name
        )
        return tuple(tool for tool in listed_tools if _names_a_search_provider(tool))

    async def _search_with_fallback_tools(
        self,
        fallback_tools: "Sequence[_SearchToolConfig]",
        query: str,
        kwargs: Mapping[str, object] | None,
        rich: RichWebSearchInput | None,
    ) -> SearchResponse | None:
        """The first answer from a fallback tool the caller's key and team may use, or None when none answered."""
        user_api_key_auth: Final = self._get_user_api_key_auth_from_kwargs(kwargs)
        for fallback_tool in fallback_tools:
            fallback_tool_name = self._selected_search_tool_name(search_tool=fallback_tool)
            if not await self._may_fall_back_to(fallback_tool_name, user_api_key_auth):
                verbose_logger.debug(
                    "WebSearchInterception: skipping fallback search tool '%s', the caller may not use it",
                    fallback_tool_name,
                )
                continue
            try:
                return await self._search_with_tool(fallback_tool, query, kwargs, rich)
            except Exception as fallback_error:  # noqa: BLE001  # any failure moves on to the next fallback tool
                verbose_logger.warning(
                    "WebSearchInterception: fallback search tool '%s' failed: %s", fallback_tool_name, fallback_error
                )
        return None

    @staticmethod
    async def _may_fall_back_to(search_tool_name: str | None, user_api_key_auth: "UserAPIKeyAuth | None") -> bool:
        if search_tool_name is None:
            return False
        if user_api_key_auth is None:
            return True

        from litellm.proxy.auth.fallback_model_access import is_search_tool_authorized_for_token

        return await is_search_tool_authorized_for_token(
            search_tool_name=search_tool_name, valid_token=user_api_key_auth
        )

    async def _search_with_tool(
        self,
        search_tool: "_SearchToolConfig | None",
        query: str,
        kwargs: Mapping[str, object] | None,
        rich: RichWebSearchInput | None,
    ) -> SearchResponse:
        """One search with ``search_tool``'s provider and params, shaped for that provider and billed to that tool."""
        search_provider: str | None = None
        search_litellm_params: Mapping[str, object] = {}
        search_tool_name: Final = self._selected_search_tool_name(search_tool=search_tool)
        if search_tool is not None:
            tool_params: Final[_SearchToolLitellmParams] = search_tool.get("litellm_params", {}) or {}
            search_litellm_params = dict[str, object](tool_params)
            search_provider = tool_params.get("search_provider")

        if not search_provider:
            self._authorize_unregistered_search_fallback(kwargs=kwargs)
            search_provider = "perplexity"
            verbose_logger.debug(
                "WebSearchInterception: No search tools configured in router, using default provider '%s'",
                search_provider,
            )

        verbose_logger.debug(
            "WebSearchInterception: Executing search for '%s' using provider '%s'", query, search_provider
        )
        user_api_key_auth: Final = self._get_user_api_key_auth_from_kwargs(kwargs)
        parent_correlation: Final = self._get_parent_request_correlation(kwargs, user_api_key_auth)
        search_metadata: Final = (
            None
            if user_api_key_auth is None
            else self._build_search_request_metadata(
                user_api_key_auth=user_api_key_auth,
                search_tool_name=search_tool_name,
                parent_correlation=parent_correlation,
            )
        )
        configured_search_kwargs: Final = {
            key: value for key, value in search_litellm_params.items() if key != "search_provider" and value is not None
        }
        # Forward the model's richer shape (objective + keyword queries)
        # only to providers whose search API takes it natively; everyone
        # else keeps the single query string the model also provided.
        query_arg: str | list[str] = query  # mutable-ok: litellm.asearch declares query as str | list[str]
        if rich and self._provider_supports_rich_search(search_provider):
            rich_queries = rich.get("search_queries")
            if rich_queries:
                query_arg = rich_queries
            rich_objective = rich.get("objective")
            if rich_objective and "objective" not in configured_search_kwargs:
                configured_search_kwargs["objective"] = rich_objective
        search_kwargs: Final = MappingProxyType(
            {
                **configured_search_kwargs,
                **parent_correlation.as_search_kwargs(),
                **sent_session_kwargs(kwargs, (kwargs or {}).get("litellm_params")),
            }
        )
        requested_domains: Final = None if kwargs is None else kwargs.get(WEBSEARCH_DOMAIN_FILTER_KEY)
        domains: Final = requested_domains if isinstance(requested_domains, WebSearchDomainFilter) else None
        provider_domain_filter: Final = self._provider_domain_filter(search_provider, configured_search_kwargs, domains)
        named_params: Final[_AsearchNamedParams] = (
            _NO_ASEARCH_NAMED if provider_domain_filter is None else {"search_domain_filter": provider_domain_filter}
        )
        with billed_separately():
            unfiltered_result: Final = (
                await litellm.asearch(query=query_arg, search_provider=search_provider, **named_params, **search_kwargs)
                if search_metadata is None
                else await litellm.asearch(
                    query=query_arg,
                    search_provider=search_provider,
                    litellm_metadata=search_metadata,
                    **named_params,
                    **search_kwargs,
                )
            )
        return (
            unfiltered_result
            if domains is None
            else WebSearchTransformation.filter_search_response(unfiltered_result, domains)
        )

    def _authorize_unregistered_search_fallback(self, kwargs: Mapping[str, object] | None) -> None:
        user_api_key_auth: Final = self._get_user_api_key_auth_from_kwargs(kwargs)
        if user_api_key_auth is None:
            return

        from litellm.proxy.auth.auth_checks import check_unregistered_search_fallback, typed_general_settings
        from litellm.proxy.proxy_server import general_settings

        check_unregistered_search_fallback(
            valid_token=user_api_key_auth, general_settings=typed_general_settings(general_settings)
        )

    async def _authorize_search_tool(
        self,
        search_tool: Mapping[str, object],
        kwargs: Mapping[str, object] | None,
    ) -> None:
        search_tool_name: Final = search_tool.get("search_tool_name")
        if not isinstance(search_tool_name, str) or not search_tool_name:
            return

        user_api_key_auth: Final = self._get_user_api_key_auth_from_kwargs(kwargs)
        if user_api_key_auth is None:
            return

        from litellm.proxy.auth.auth_checks import can_token_call_search_tool

        await can_token_call_search_tool(search_tool_name=search_tool_name, valid_token=user_api_key_auth)

    @staticmethod
    def _build_search_request_metadata(
        user_api_key_auth: "UserAPIKeyAuth",
        search_tool_name: str | None,
        parent_correlation: _ParentRequestCorrelation,
    ) -> Mapping[str, object]:
        """
        Spend-tracking metadata for the intercepted search, so its provider cost is logged
        and billed against the key/user/team that made the originating LLM request instead
        of being dropped by the proxy's spend hook for lack of an owner.
        """
        from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

        user_api_key_metadata: Final[StandardLoggingUserAPIKeyMetadata] = (
            LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_auth)
        )
        return {
            **user_api_key_metadata,
            **LiteLLMProxyRequestSetup.get_tenant_logging_metadata(user_api_key_auth),
            **parent_correlation.as_search_metadata(),
            "model_group": search_tool_name,
            "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_auth),
            "user_api_key_auth": user_api_key_auth,
        }

    @staticmethod
    def _get_parent_request_correlation(
        kwargs: Mapping[str, object] | None,
        user_api_key_auth: "UserAPIKeyAuth | None",
    ) -> _ParentRequestCorrelation:
        """Read the originating request's ids from the hook kwargs, which are either the raw call
        kwargs (metadata/litellm_metadata at top level) or a logging payload (under litellm_params)."""
        if not kwargs:
            return _ParentRequestCorrelation(None, None, None, None)
        litellm_params: Final = _as_str_mapping(kwargs.get("litellm_params"))
        scopes: Final[tuple[Mapping[str, object], ...]] = (
            (kwargs,) if litellm_params is None else (kwargs, litellm_params)
        )
        metadatas: Final[tuple[Mapping[str, object], ...]] = tuple(
            metadata
            for scope in scopes
            for metadata_key in ("metadata", "litellm_metadata")
            if (metadata := _as_str_mapping(scope.get(metadata_key))) is not None
        )

        def first_str(scope_key: str | None, metadata_key: str | None) -> str | None:
            candidates: Final[tuple[object, ...]] = (
                *(scope.get(scope_key) for scope in scopes if scope_key is not None),
                *(metadata.get(metadata_key) for metadata in metadatas if metadata_key is not None),
            )
            return next((value for value in candidates if isinstance(value, str) and value), None)

        parent_otel_span: Final[object | None] = next(
            (span for metadata in metadatas if (span := metadata.get("litellm_parent_otel_span")) is not None),
            None if user_api_key_auth is None else user_api_key_auth.parent_otel_span,
        )
        return _ParentRequestCorrelation(
            session_id=first_str("litellm_session_id", "session_id"),
            trace_id=first_str("litellm_trace_id", "trace_id"),
            parent_request_id=first_str("litellm_call_id", None),
            parent_otel_span=parent_otel_span,
        )

    @staticmethod
    def _selected_search_tool_name(search_tool: Mapping[str, object] | None) -> str | None:
        if search_tool is None:
            return None
        search_tool_name: Final = search_tool.get("search_tool_name")
        return search_tool_name if isinstance(search_tool_name, str) and search_tool_name else None

    @staticmethod
    def _get_user_api_key_auth_from_kwargs(kwargs: Mapping[str, object] | None) -> "UserAPIKeyAuth | None":
        if not kwargs:
            return None

        for metadata_key in ("metadata", "litellm_metadata"):
            metadata = kwargs.get(metadata_key)
            if isinstance(metadata, dict) and metadata.get("user_api_key_auth") is not None:
                return metadata["user_api_key_auth"]

        litellm_params: Final = kwargs.get("litellm_params")
        if not isinstance(litellm_params, dict):
            return None

        for metadata_key in ("metadata", "litellm_metadata"):
            metadata = litellm_params.get(metadata_key)
            if isinstance(metadata, dict) and metadata.get("user_api_key_auth") is not None:
                return metadata["user_api_key_auth"]

        return None

    def _select_search_tool_from_router(self, llm_router: "Router | None") -> "_SearchToolConfig | None":
        if llm_router is None:
            return None
        settings: Final = llm_router.settings()
        if not settings.is_set("search_tools"):
            return None
        search_tools: Final = tuple(settings.search_tools or ())
        return self._select_search_tool_from_list(search_tools=search_tools, source="router")

    def _select_search_tool_from_list(
        self,
        search_tools: Sequence[_SearchToolConfig],
        source: str,
    ) -> "_SearchToolConfig | None":
        if self.search_tool_name:
            matching_tools: Final = tuple(
                tool for tool in search_tools if tool.get("search_tool_name") == self.search_tool_name
            )
            if matching_tools:
                search_provider = (matching_tools[0].get("litellm_params", {}) or {}).get("search_provider")
                verbose_logger.debug(
                    "WebSearchInterception: Found search tool '%s' from %s with provider '%s'",
                    self.search_tool_name,
                    source,
                    search_provider,
                )
                return matching_tools[0]
            verbose_logger.debug(
                "WebSearchInterception: Search tool '%s' not found in %s, falling back to first available or perplexity",
                self.search_tool_name,
                source,
            )

        if search_tools:
            first_tool: Final = search_tools[0]
            search_provider = (first_tool.get("litellm_params", {}) or {}).get("search_provider")
            verbose_logger.debug(
                "WebSearchInterception: Using first available search tool from %s with provider '%s'",
                source,
                search_provider,
            )
            return first_tool

        return None

    async def _execute_chat_completion_agentic_loop(
        self,
        model: str,
        messages: list[dict[str, object]],
        tool_calls: list[dict[str, object]],
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        stream: bool,
        kwargs: Mapping[str, object],
        response_format: str = "openai",
    ) -> "ModelResponse | CustomStreamWrapper":
        """Legacy path: execute search + build patch + run follow-up call."""
        request_patch: Final = await self._build_chat_completion_request_patch(
            model=model,
            messages=messages,
            tool_calls=tool_calls,
            optional_params=dict[str, object](optional_params),
            kwargs=dict[str, object](kwargs),
            logging_obj=logging_obj,
            response_format=response_format,
        )
        if request_patch.messages is None:
            raise ValueError("WebSearchInterception: missing follow-up messages")
        merged_params: Final = {**optional_params, **request_patch.optional_params}
        params: Final = {
            **{key: value for key, value in merged_params.items() if key != "tool_choice"},
            **_kept_allowed_tools_tool_choice(merged_params),
        }
        patch_kwargs: Final = dict[str, object](request_patch.kwargs)
        return await litellm.acompletion(
            model=request_patch.model or model,
            messages=request_patch.messages,
            **_NO_ACOMPLETION_NAMED,
            **params,
            **patch_kwargs,
        )

    async def _build_chat_completion_request_patch(
        self,
        model: str,
        messages: list[dict[str, object]],
        tool_calls: list[dict[str, object]],
        optional_params: Mapping[str, object],
        kwargs: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        response_format: str = "openai",
    ) -> AgenticLoopRequestPatch:
        """Execute litellm.search() and build chat-completion rerun patch."""
        capped: Final = self._is_capped_call(
            kwargs.get("custom_llm_provider"), kwargs, None, CHAT_COMPLETION_AGENTIC_SURFACE
        )
        search_outcomes: Final = await self._search_outcomes(tool_calls, kwargs, capped)
        final_search_results: Final = [
            WebSearchTransformation.search_outcome_text(outcome) for outcome in search_outcomes
        ]

        # Build assistant and tool messages using transformation
        (
            assistant_message,
            tool_messages_or_user,
        ) = WebSearchTransformation.transform_response(
            tool_calls=tool_calls,
            search_results=final_search_results,
            response_format=response_format,
        )

        # Make follow-up request with search results
        # For OpenAI format, tool_messages_or_user is a list of tool messages
        if response_format == "openai":
            follow_up_messages = messages + [assistant_message] + cast(list[dict], tool_messages_or_user)
        else:
            # For Anthropic format (shouldn't happen in this method, but handle it)
            follow_up_messages = messages + [
                assistant_message,
                cast(dict, tool_messages_or_user),
            ]

        verbose_logger.debug("WebSearchInterception: Making follow-up chat completion request with search results")
        verbose_logger.debug("WebSearchInterception: Follow-up messages count: %s", len(follow_up_messages))

        # Remove internal parameters that shouldn't be passed to follow-up request
        internal_params: Final = {
            "_websearch_interception",
            "acompletion",
            "litellm_logging_obj",
            "custom_llm_provider",
            "model_alias_map",
            "stream_response",
            "custom_prompt_dict",
        }
        kwargs_for_followup: Final = {
            k: v for k, v in kwargs.items() if not k.startswith("_websearch_interception") and k not in internal_params
        }

        full_model_name: Final = _caller_model(model, logging_obj, kwargs)

        verbose_logger.debug(
            "WebSearchInterception: Built chat completion request patch model=%s messages=%d",
            full_model_name,
            len(follow_up_messages),
        )

        chat_params: Final = _STR_KEYED_MAPPING.validate_python(optional_params)
        tools_param: Final = chat_params.get("tools")
        optional_params_clean: Final = {
            **{
                k: v
                for k, v in optional_params.items()
                if k
                not in {
                    "tools",
                    "tool_choice",
                    "extra_body",
                    "model_alias_map",
                    "stream_response",
                    "custom_prompt_dict",
                }
            },
            **_kept_allowed_tools_tool_choice(chat_params),
        }
        tool_params: Final = (
            _without_tool_only_chat_params(
                self._final_followup_tool_params(
                    tools_param,
                    chat_params.get("tool_choice"),
                    is_web_search_tool_chat_completion,
                    "none",
                    "auto",
                    _accepts_tool_choice_none(full_model_name, kwargs.get("custom_llm_provider")),
                )
            )
            if capped
            else ({} if tools_param is None else {"tools": tools_param})
        )

        return AgenticLoopRequestPatch(
            model=full_model_name,
            messages=follow_up_messages,
            optional_params={**optional_params_clean, **tool_params},
            kwargs={
                **kwargs_for_followup,
                "litellm_metadata": self._followup_loop_position(kwargs, None).as_metadata(kwargs),
            },
        )

    async def _create_empty_search_result(
        self,
    ) -> tuple[str, SearchResponse | None]:
        """Create an empty search result for tool calls without queries"""
        return "No search query provided", None

    @staticmethod
    def initialize_from_proxy_config(
        litellm_settings: Mapping[str, WebSearchInterceptionConfig],
        callback_specific_params: Mapping[str, object],
    ) -> "WebSearchInterceptionLogger":
        """
        Static method to initialize WebSearchInterceptionLogger from proxy config.

        Used in callback_utils.py to simplify initialization logic.

        Args:
            litellm_settings: Dictionary containing litellm_settings from proxy_config.yaml
            callback_specific_params: Dictionary containing callback-specific parameters

        Returns:
            Configured WebSearchInterceptionLogger instance

        Example:
            From callback_utils.py:
                websearch_obj = WebSearchInterceptionLogger.initialize_from_proxy_config(
                    litellm_settings=litellm_settings,
                    callback_specific_params=callback_specific_params
                )
        """
        # Get websearch_interception_params from litellm_settings or callback_specific_params
        websearch_params: WebSearchInterceptionConfig = {}
        if "websearch_interception_params" in litellm_settings:
            settings_view: Final[_WebSearchSettingsView] = {
                "websearch_interception_params": litellm_settings["websearch_interception_params"]
            }
            websearch_params = settings_view["websearch_interception_params"]
        elif "websearch_interception" in callback_specific_params and isinstance(
            callback_specific_params["websearch_interception"], dict
        ):
            websearch_params = cast(
                WebSearchInterceptionConfig,
                callback_specific_params["websearch_interception"],
            )

        # Use classmethod to initialize from config
        return WebSearchInterceptionLogger.from_config_yaml(websearch_params)
