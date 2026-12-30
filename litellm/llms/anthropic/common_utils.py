"""
This file contains common utils for anthropic calls.
"""

import base64
import copy
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable, Container, Iterable, Mapping, MutableMapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain, filterfalse, product, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Final, Literal, TypeVar
from urllib.parse import quote, urlparse

import httpx
from pydantic import BeforeValidator, ConfigDict, Field, JsonValue, StrictBool, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import in_unsent_transform, litellm_built_history
from litellm.anthropic_beta_headers_manager import filter_and_transform_beta_headers, resolve_beta_provider
from litellm.constants import (
    ADVISOR_NATIVE_PROVIDERS,
    ANTHROPIC_BILLING_METADATA_PREFIX,
    ANTHROPIC_COMPATIBLE_MAX_USER_ID_LENGTH,
    ANTHROPIC_MAX_USER_ID_LENGTH,
    DEFAULT_MODEL_CREATED_AT_TIME,
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
    DROP_UNSUPPORTED_PARAMS_HINT,
)
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    drops_unsupported_params,
    lax_bool,
)
from litellm.litellm_core_utils.get_llm_provider_logic import declared_provider, inferred_provider
from litellm.litellm_core_utils.prompt_templates.common_utils import is_unrendered_block
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    get_file_ids_from_messages,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    anthropic_tool_search_result,
    find_anthropic_server_tool_result,
    message_field,
    parts_of,
    string_field,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    is_encrypted_reasoning_block,
    is_unsignable_thinking_block,
    native_redacted_thinking_data,
)
from litellm.litellm_core_utils.reasoning_effort_utils import DroppedThinkingBudget, non_numeric_thinking_budget_error
from litellm.litellm_core_utils.routing_common_utils import get_request_team_id
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.wif import (
    aget_anthropic_wif_token,
    anthropic_base_without_chat_suffix,
    get_anthropic_wif_token,
    warn_if_static_credential_shadows_federation,
)
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers, provider_oauth_token
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.anthropic import (
    ANTHROPIC_ADVISOR_TOOL_TYPE,
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_HOSTED_TOOLS,
    ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER,
    ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,
    ANTHROPIC_OAUTH_BETA_HEADER,
    ANTHROPIC_OAUTH_TOKEN_PREFIX,
    ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX,
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
    ANTHROPIC_TOOL_SEARCH_TOOL_TYPES,
    FIRST_PARTY_ANTHROPIC_API_PROVIDERS,
    LEGACY_THINKING_DISPLAY_UPDATES_PROVIDERS,
    AllAnthropicPassThroughMessageValues,
    AllAnthropicToolsValues,
    AnthropicMcpServerTool,
    AnthropicMessagesToolChoice,
    AnthropicThinkingParam,
    AnthropicToolSearchToolResultBlock,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantToolCall,
    ChatCompletionToolCallFunctionChunk,
)
from litellm.types.proxy.auth.special_headers import SpecialHeaders
from litellm.types.proxy.model_listing import ModelInfoResponse
from litellm.types.responses.main import (
    ResponseFunctionWebSearch,
    web_search_call_tool_id,
    with_hosted_web_tool_arguments,
)
from litellm.types.utils import (
    OPENAI_RESPONSE_HEADERS,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Delta,
    LlmProviders,
    Message,
    chat_completion_tool_call_from_dict,
)

if TYPE_CHECKING:
    from litellm.router_api import RouterRegistry

_MessageT = TypeVar("_MessageT")
_SentT = TypeVar("_SentT")

DROP_FORCED_TOOL_CHOICE_WARNING: Final = (
    "Downgrading forced tool_choice to 'auto' for model=%s (drop_params=True): this model rejects tool_choice type "
    "'any'/'tool' with a 400 because thinking is always on and a forced call would skip it."
)
DROP_DISABLED_THINKING_WARNING: Final = (
    "Dropping `thinking={'type': 'disabled'}` for model=%s: thinking is always on for this model and cannot be "
    "disabled (the alternative is a provider 400). The model will still think adaptively, its response can contain "
    "thinking blocks, and those thinking tokens are billed as output tokens."
)
DROP_SERVER_SIDE_FALLBACK_BETA_WARNING: Final = (
    "Dropping the %s beta for model=%s (drop_params=True): neither its model_info nor the model cost map lists "
    "server-side fallback support for it. Set model_info.supports_server_side_fallback: true on a deployment whose "
    "model supports it."
)
DROP_UNPAIRED_ADVISOR_BLOCKS_WARNING: Final = (
    "Dropping %d advisor block(s) from the message history for model=%s (drop_params=True): their id is not a "
    "non-empty string or matches no other advisor block, so the provider would reject them."
)

# Anthropic error `type` (both the JSON error body and SSE `event: error`
# payloads use this field) mapped to the HTTP status code it corresponds to.
ANTHROPIC_ERROR_STATUS_CODE_MAP: Final = MappingProxyType(
    {
        "invalid_request_error": 400,
        "authentication_error": 401,
        "permission_error": 403,
        "not_found_error": 404,
        "rate_limit_error": 429,
        "api_error": 500,
        "overloaded_error": 503,
        "timeout_error": 504,
    }
)


def anthropic_error_frame_exception(error_type: str, message: str, status_code: int, model: str) -> Exception:
    """The exception the pre-stream mapping raises for an HTTP answer carrying this frame's body and status, so a
    retry policy's per-class budget governs an `event: error` frame the way it governs the same error before the
    stream opened: an overloaded frame is the InternalServerError a real 529 answer is, whatever status the frame
    map gives it."""
    from litellm.litellm_core_utils.exception_mapping_utils import exception_type

    frame_body: Final = json.dumps({"type": "error", "error": {"type": error_type, "message": message}})
    frame_error: Final = AnthropicError(status_code=status_code, message=frame_body)
    try:
        exception_type(model=model, original_exception=frame_error, custom_llm_provider="anthropic")
    except Exception as raised:  # noqa: BLE001  # exception_type hands the mapped error back by raising it
        return raised.with_traceback(None)
    return frame_error


_BEDROCK_VERSION_SUFFIX_RE: Final = re.compile(r"-v\d+(?::\d+)?$")
_INFERENCE_PROFILE_MINOR_RE: Final = re.compile(r":\d+$")
_DATED_RELEASE_SUFFIX_RE: Final = re.compile(r"-\d{8}$")
_DOTTED_VERSION_RE: Final = re.compile(r"(\d)\.(\d)")
EFFORT_CAPABILITY_KEYS: Final = (
    "supports_output_config",
    *(f"supports_{level}_reasoning_effort" for level in ("low", "minimal", "medium", "high", "xhigh", "max")),
)
_CLAUDE_CODE_BILLING_HEADER_PREFIX: Final = "x-anthropic-billing-header:"
_CLAUDE_CODE_BILLING_REQUIRED_KEYS: Final = frozenset({"cc_version", "cc_entrypoint"})
_CLAUDE_CODE_COUNTER_RE: Final = re.compile(r"[0-9]{1,8}")
_CLAUDE_CODE_TAG_WORD: Final = r"[A-Za-z]{1,16}[0-9]{0,3}"
_CLAUDE_CODE_TAG_PATTERN: Final = rf"(?=.{{1,32}}\Z){_CLAUDE_CODE_TAG_WORD}(?:[_.-]{_CLAUDE_CODE_TAG_WORD})*"
_CLAUDE_CODE_TAG_RE: Final = re.compile(_CLAUDE_CODE_TAG_PATTERN)
_CLAUDE_CODE_TURN_ORIGINS: Final = (
    "human",
    "sdk",
    "scheduled",
    "task_notification",
    "auto_continuation",
    "peer",
    "host_synthetic",
    "system",
    "unknown",
)
_CLAUDE_CODE_BILLING_FIELD_VALUES: Final = MappingProxyType(
    {
        "cc_version": re.compile(r"\d+\.\d+\.\d+(?:\.[0-9a-f]{3})?"),
        "cch": re.compile(r"[0-9a-f]{5}"),
        "cc_is_subagent": re.compile(r"true"),
        "cc_prompt_id": re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"),
        "cc_turn_origin": re.compile("|".join(map(re.escape, _CLAUDE_CODE_TURN_ORIGINS))),
        "cc_prompt_index": _CLAUDE_CODE_COUNTER_RE,
        "cc_turn_index": _CLAUDE_CODE_COUNTER_RE,
        "cc_prev_prompt_index": _CLAUDE_CODE_COUNTER_RE,
        "cc_prev_turn_index": _CLAUDE_CODE_COUNTER_RE,
        "cc_expect_cached": _CLAUDE_CODE_COUNTER_RE,
        "cc_entrypoint": re.compile(rf"claude-desktop-3p|{_CLAUDE_CODE_TAG_PATTERN}"),
        "cc_gateway": re.compile(r"1|env"),
        "cc_prev_req": re.compile(rf"req_01[0-9A-Za-z]{{20,24}}|{_CLAUDE_CODE_TAG_PATTERN}"),
        "cc_prev_msg": re.compile(rf"msg_01[0-9A-Za-z]{{20,24}}|{_CLAUDE_CODE_TAG_PATTERN}"),
        "cc_project": re.compile(rf"claude_proj_01[0-9A-Za-z]{{20,24}}|{_CLAUDE_CODE_TAG_PATTERN}"),
    }
)
OBJECT_MAPPING_ADAPTER: Final = TypeAdapter(dict[object, object])
OBJECT_LIST_ADAPTER: Final = TypeAdapter(list[object])
_SERVER_TOOL_CALLS_ADAPTER: Final = TypeAdapter(tuple[ChatCompletionAssistantToolCall, ...])
_SERVER_TOOL_CALL_ADAPTER: Final = TypeAdapter(ChatCompletionAssistantToolCall)
_SERVER_CALL_FIELD_KEYS: Final = ("server_tool_calls", "web_search_calls")
_SERVER_STATE_FIELD_KEYS: Final = ("server_tool_calls", "tool_results", "container")
_WEB_SEARCH_CALL_ADAPTER: Final = TypeAdapter(ResponseFunctionWebSearch)
_TOOL_CALL_FIELDS_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_MCP_TOOL_NAMES_ADAPTER: Final = TypeAdapter(tuple[str, ...])
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


_CLAUDE_CODE_USER_AGENT_PREFIXES: Final = ("claude-cli/", "claude-code/")

NATIVE_COMPACTION_PROVIDERS: Final = FIRST_PARTY_ANTHROPIC_API_PROVIDERS | {"azure_ai", "vertex_ai"}


def is_claude_tool_target(custom_llm_provider: str | None, model: str) -> bool:
    if custom_llm_provider in FIRST_PARTY_ANTHROPIC_API_PROVIDERS:
        return True
    model_lower: Final = model.lower()
    if custom_llm_provider == "bedrock":
        return "claude" in model_lower or ("arn:" in model_lower and ":bedrock:" in model_lower)
    if custom_llm_provider == "azure_ai" or custom_llm_provider == "vertex_ai":
        return "claude" in model_lower
    return False


def is_claude_model_target(custom_llm_provider: str | None, model: str) -> bool:
    return "claude" in model.lower() and is_claude_tool_target(custom_llm_provider, model)


_SIGNED_MODEL_NAME_RE: Final = re.compile(rb"\x32([\x07-\x7f])(claude-[a-zA-Z0-9.@-]+)")


def _decoded_signature(thinking_block: object) -> bytes | None:
    signature: Final = message_field(thinking_block, "signature") or message_field(thinking_block, "data")
    if not isinstance(signature, str):
        return None
    try:
        return base64.b64decode(signature)
    except ValueError:
        return None


def thinking_block_writer(thinking_block: object) -> str | None:
    """
    Claude signs a thinking block with a protobuf message whose field 6 is the
    name of the model that wrote it, stored as a length byte then the name.
    Newer models encrypt that part, so their blocks give ``None``.
    """
    signed: Final = _decoded_signature(thinking_block)
    name: Final = None if signed is None else _SIGNED_MODEL_NAME_RE.search(signed)
    return None if name is None else name[2][: name[1][0]].decode()


_SIGNED_NARRATION_KIND: Final = b"\x42\x09narration"


def is_narration_block(thinking_block: object) -> bool:
    """
    Field 8 of the signature is the kind of block. Claude 5.6 writes a
    ``narration`` block straight after a ``thinking`` one, with no step between.
    """
    signed: Final = _decoded_signature(thinking_block)
    return signed is not None and _SIGNED_NARRATION_KIND in signed


_UNSIGNED_THINKING_DOMAINS: Final = (
    "deepseek.com",
    "minimax.io",
    "minimaxi.com",
    "tencentcloudmaas.com",
    "z.ai",
    "bigmodel.cn",
)

_UNSIGNED_THINKING_PROVIDERS: Final = frozenset({"deepseek", "minimax", "tencent", "zai", "bigmodel"})


def replays_unsigned_thinking(api_base: str) -> bool:
    host: Final = urlparse(api_base if "://" in api_base else f"https://{api_base}").hostname or ""
    return any(host == domain or host.endswith(f".{domain}") for domain in _UNSIGNED_THINKING_DOMAINS)


def verifies_claude_thinking_signatures(custom_llm_provider: str | None, model: str, api_base: str | None) -> bool:
    if "claude" not in model.lower() or custom_llm_provider in _UNSIGNED_THINKING_PROVIDERS:
        return False
    upstream: Final = (
        AnthropicModelInfo.resolve_anthropic_api_base(api_base) if custom_llm_provider == "anthropic" else api_base
    )
    return upstream is None or not replays_unsigned_thinking(upstream)


_ANY_MODEL_ANTHROPIC_PROTOCOL_ROUTES: Final = frozenset({"anthropic", "opencode", "opencode_go"})


def chat_target_keeps_unsigned_thinking(
    custom_llm_provider: str, model: str, base_model: str | None, api_base: str | None
) -> bool:
    return custom_llm_provider in _ANY_MODEL_ANTHROPIC_PROTOCOL_ROUTES and not any(
        verifies_claude_thinking_signatures(custom_llm_provider, name, api_base) for name in (model, base_model) if name
    )


def _hoistable_defer_loading(tool_dict: Mapping[object, object], custom: object) -> bool | None:
    if not isinstance(custom, dict) or "defer_loading" in tool_dict:
        return None
    defer_loading: Final = OBJECT_MAPPING_ADAPTER.validate_python(custom).get("defer_loading")
    return defer_loading if isinstance(defer_loading, bool) else None


def _tool_without_custom_field(tool: object, hoist_defer_loading: bool, drop_custom: bool) -> object:
    if not isinstance(tool, dict):
        return tool

    if "custom" not in tool:
        return tool

    tool_dict: Final = OBJECT_MAPPING_ADAPTER.validate_python(tool)

    custom: Final = tool_dict["custom"]
    without_custom: Final = {key: value for key, value in tool_dict.items() if key != "custom"}
    defer_loading: Final = _hoistable_defer_loading(tool_dict, custom) if hoist_defer_loading else None
    if defer_loading is None:
        return without_custom if drop_custom else tool_dict

    unhoisted: Final = {
        key: value for key, value in OBJECT_MAPPING_ADAPTER.validate_python(custom).items() if key != "defer_loading"
    }
    kept_custom: Final = {"custom": unhoisted} if unhoisted and not drop_custom else {}
    return {**without_custom, "defer_loading": defer_loading, **kept_custom}


def tools_without_custom_field(tools: Sequence[object], hoist_defer_loading: bool, drop_custom: bool) -> list[object]:
    return [_tool_without_custom_field(tool, hoist_defer_loading, drop_custom) for tool in tools]


def selects_mcp_toolsets(betas: Iterable[str]) -> bool:
    mcp_client_betas: Final = frozenset(beta.strip() for beta in betas if beta.strip().startswith("mcp-client-"))
    return bool(mcp_client_betas) and ANTHROPIC_BETA_HEADER_VALUES.MCP_CLIENT_2025_04_04.value not in mcp_client_betas


def _mcp_toolset(server: Mapping[object, object]) -> Mapping[str, object] | None:
    settings: Final = validated_object_mapping(server.get("tool_configuration") or {})
    if settings is None:
        return None
    toolset: Final[Mapping[str, object]] = {"type": "mcp_toolset", "mcp_server_name": server.get("name")}
    enabled: Final = settings.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        return None
    if settings.get("allowed_tools") is not None:
        try:
            allowed_tools: Final = _MCP_TOOL_NAMES_ADAPTER.validate_python(settings.get("allowed_tools"))
        except ValidationError:
            return None
        return {
            **toolset,
            "default_config": {"enabled": False},
            "configs": {name: {"enabled": enabled is not False} for name in allowed_tools},
        }
    return toolset if enabled is None else {**toolset, "default_config": {"enabled": enabled}}


def with_mcp_toolsets(request: Mapping[str, object], headers: Mapping[str, str]) -> Mapping[str, object]:
    if not selects_mcp_toolsets(headers.get("anthropic-beta", "").split(",")):
        return request
    servers: Final = tuple(map(validated_object_mapping, validated_object_list(request.get("mcp_servers")) or ()))
    toolsets: Final = tuple(None if server is None else _mcp_toolset(server) for server in servers)
    if not toolsets or any(toolset is None for toolset in toolsets):
        return request
    return {
        **request,
        "mcp_servers": [
            {field: value for field, value in (server or {}).items() if field != "tool_configuration"}
            for server in servers
        ],
        "tools": [*(validated_object_list(request.get("tools")) or ()), *toolsets],
    }


def anthropic_pass_through_api_base() -> str:
    return os.getenv("ANTHROPIC_API_BASE") or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"


def _same_host_and_port(url: httpx.URL, other: str) -> bool:
    try:
        other_url: Final = httpx.URL(other)
    except httpx.InvalidURL:
        return False
    return (url.host, url.port) == (other_url.host, other_url.port)


def anthropic_upstream_user_id_limit(url: str) -> int | None:
    upstream: Final = httpx.URL(url)
    if not upstream.path.removesuffix("/").endswith("/v1/messages"):
        return None
    if upstream.host == "api.anthropic.com":
        return ANTHROPIC_MAX_USER_ID_LENGTH
    return (
        ANTHROPIC_COMPATIBLE_MAX_USER_ID_LENGTH
        if _same_host_and_port(upstream, anthropic_pass_through_api_base())
        else None
    )


def _has_email_shape(token: str) -> bool:
    at_sign: Final = token.find("@", 1)
    return at_sign != -1 and token.find(".", at_sign + 2, -1) != -1


def anthropic_accepts_user_id(user_id: str, max_length: int) -> bool:
    return len(user_id) <= max_length and user_id.isprintable() and not any(map(_has_email_shape, user_id.split()))


def is_anthropic_messages_url(url: str) -> bool:
    """Check whether a URL addresses Anthropic's Messages API."""
    parsed_url: Final = urlparse(url)
    return parsed_url.hostname == "api.anthropic.com" or parsed_url.path.removesuffix("/").endswith("/v1/messages")


def _message_blocks(message: object) -> Sequence[object]:
    fields: Final = as_str_mapping(message)
    blocks: Final = validated_object_list(fields.get("content")) if fields is not None else None
    return blocks or ()


def _is_signed_compaction_block(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") != "compaction":
        return False
    signature: Final = fields.get("signature")
    return isinstance(signature, str) and bool(signature)


def carries_signed_compaction_block(messages: Sequence[object]) -> bool:
    return any(map(_is_signed_compaction_block, chain.from_iterable(map(_message_blocks, messages))))


def _is_fallback_block(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    return fields is not None and fields.get("type") == "fallback"


def carries_fallback_block(messages: Sequence[object]) -> bool:
    return any(map(_is_fallback_block, chain.from_iterable(map(_message_blocks, messages))))


def _without_unrendered_content(message: Mapping[str, object]) -> Mapping[str, object]:
    blocks: Final = as_object_list(message.get("content"))
    if blocks is None:
        return message
    return {**message, "content": [block for block in blocks if not is_unrendered_block(block)]}


def without_unrendered_blocks(messages: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    return tuple(map(_without_unrendered_content, messages))


def _as_sent_text(block: JsonValue) -> tuple[JsonValue, ...]:
    if not is_unrendered_block(block):
        return (block,)
    fields: Final = as_str_mapping(block)
    text: Final = None if fields is None else fields.get("text")
    return ({"type": "text", "text": text},) if isinstance(text, str) and text else ()


def _with_unrendered_text_content(message: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    content: Final = message.get("content")
    if not isinstance(content, list):
        return message
    return {**message, "content": list(chain.from_iterable(map(_as_sent_text, content)))}


def with_unrendered_blocks_as_text(messages: Sequence[Mapping[str, JsonValue]]) -> tuple[Mapping[str, JsonValue], ...]:
    return tuple(map(_with_unrendered_text_content, messages))


def requires_native_compaction_beta(
    custom_llm_provider: str,
    optional_params: Mapping[str, object],
    messages: Sequence[object],
) -> bool:
    return custom_llm_provider in NATIVE_COMPACTION_PROVIDERS and (
        optional_params.get("compaction") is not None or carries_signed_compaction_block(messages)
    )


def anthropic_context_management(context_management: JsonValue) -> JsonValue:
    if not isinstance(context_management, list):
        return context_management
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    edits: Final = AnthropicConfig.map_openai_context_management_to_anthropic(
        [entry for entry in context_management if isinstance(entry, dict)]
    )
    return context_management if edits is None else _JSON_VALUE.validate_python(edits)


def _context_management_edits(spec: JsonValue) -> Sequence[object]:
    mapping: Final = as_str_mapping(spec)
    return (validated_object_list(mapping.get("edits")) if mapping is not None else None) or ()


def context_management_with_edits(context_management: JsonValue) -> JsonValue:
    spec: Final = anthropic_context_management(context_management)
    return spec if _context_management_edits(spec) else None


def context_management_betas(context_management: JsonValue) -> tuple[str, ...]:
    edits: Final = _context_management_edits(anthropic_context_management(context_management))
    edit_types: Final = tuple(edit.get("type") for edit in map(as_str_mapping, edits) if edit is not None)
    return tuple(
        beta
        for beta, used in (
            (ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value, "compact_20260112" in edit_types),
            (
                ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
                any(edit_type != "compact_20260112" for edit_type in edit_types),
            ),
        )
        if used
    )


def count_tokens_feature_betas(
    custom_llm_provider: str,
    optional_params: Mapping[str, object],
    messages: Sequence[object],
) -> tuple[str, ...]:
    return tuple(
        beta
        for beta, used in (
            (
                ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_09_04.value,
                requires_native_compaction_beta(custom_llm_provider, optional_params, messages),
            ),
            (
                ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,
                AnthropicModelInfo().is_mid_conversation_tool_change_used(messages),
            ),
            (ANTHROPIC_BETA_HEADER_VALUES.SERVER_SIDE_FALLBACK_2026_06_01.value, carries_fallback_block(messages)),
        )
        if used
    )


def supports_anthropic_cache_control(
    model: str, custom_llm_provider: str | None, model_info: Mapping[str, object] | None = None
) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    try:
        provider: Final = custom_llm_provider if custom_llm_provider is not None else get_llm_provider(model=model)[1]
    except Exception:  # noqa: BLE001  # Optional caching must not block an unroutable request
        return False
    identified_model: Final = model if "claude" in model.lower() else _bedrock_base_model(provider, model_info) or model
    return (
        provider in ("anthropic", "anthropic_google_cloud", "bedrock", "vertex_ai", "azure_ai")
        and "claude" in identified_model.lower()
        and _deployment_supports_prompt_caching(identified_model, provider, model_info)
    )


def _bedrock_base_model(provider: str, model_info: Mapping[str, object] | None) -> str | None:
    if provider != "bedrock" or model_info is None:
        return None
    base_model: Final = model_info.get("base_model")
    return base_model if isinstance(base_model, str) else None


def _deployment_supports_prompt_caching(model: str, provider: str, model_info: Mapping[str, object] | None) -> bool:
    from litellm.utils import catalog_with_runtime_registrations, get_model_info, supports_prompt_caching

    declared: Final = None if model_info is None else lax_bool(model_info.get("supports_prompt_caching"))
    if declared is not None:
        return declared
    live: Final = supports_prompt_caching(model=model, custom_llm_provider=provider)
    if model_info is None:
        return live
    try:
        key: Final = get_model_info(model=model, custom_llm_provider=provider).get("key")
    except Exception:  # noqa: BLE001  # an unmapped model keeps the live answer
        return live
    catalog_entry: Final = catalog_with_runtime_registrations().get(key)
    return live if catalog_entry is None else catalog_entry.get("supports_prompt_caching") is True


def _tool_config_point_control(points: object) -> Mapping[object, object] | None:
    point_fields: Final = tuple(validated_object_mapping(point) for point in validated_object_list(points) or ())
    tool_config_point: Final = next(
        (fields for fields in point_fields if fields is not None and fields.get("location") == "tool_config"), None
    )
    if tool_config_point is None:
        return None
    control: Final = tool_config_point.get("control")
    return {"type": "ephemeral"} if control is None else validated_object_mapping(control)


def tools_marked_for_a_tool_config_point(tools: object, points: object) -> tuple[object, ...] | None:
    """Put the ``tool_config`` point's breakpoint on the last tool Anthropic caches.

    Anthropic caches tools as one prefix ending at the marked tool, so the last one carries
    the mark, skipping tool-search tools whose transform drops cache markers and deferred tools,
    which Anthropic refuses to mark. A client that already marked a tool keeps its own breakpoint.
    Returns ``None`` when nothing is marked.
    """
    control: Final = _tool_config_point_control(points)
    tool_list: Final = validated_object_list(tools) or ()
    tool_fields: Final = tuple(validated_object_mapping(tool) for tool in tool_list)
    if control is None or any(fields is not None and "cache_control" in fields for fields in tool_fields):
        return None
    cacheable: Final = tuple(
        (position, fields)
        for position, fields in enumerate(tool_fields)
        if fields is not None
        and fields.get("type") not in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES
        and fields.get("defer_loading") is not True
    )
    if not cacheable:
        return None
    position, fields = cacheable[-1]
    return (*tool_list[:position], {**fields, "cache_control": control}, *tool_list[position + 1 :])


def is_claude_code_user_agent(user_agent: str) -> bool:
    """Claude Code sends its API calls through the Anthropic SDK as `claude-cli/<version>` and its own
    fetches, such as gateway model discovery, as `claude-code/<version>`"""
    return user_agent.startswith(_CLAUDE_CODE_USER_AGENT_PREFIXES)


def validated_object_mapping(value: object) -> dict[object, object] | None:
    try:
        return OBJECT_MAPPING_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def validated_object_list(value: object) -> Sequence[object] | None:
    try:
        return OBJECT_LIST_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _claude_code_billing_fields(text: str) -> tuple[tuple[str, str], ...] | None:
    stripped: Final = text.strip()
    if "\n" in stripped or "\r" in stripped or not stripped.startswith(_CLAUDE_CODE_BILLING_HEADER_PREFIX):
        return None
    fields: Final = tuple(
        field
        for raw_field in stripped.removeprefix(_CLAUDE_CODE_BILLING_HEADER_PREFIX).split(";")
        if (field := raw_field.strip())
    )
    if not fields or any("=" not in field for field in fields):
        return None
    parsed_fields: Final = tuple(
        (parts[0].strip(), parts[1].strip()) for field in fields for parts in (field.split("=", 1),)
    )
    if any(not key or not value for key, value in parsed_fields):
        return None
    return parsed_fields


def _is_claude_code_billing_field(key: str, value: str) -> bool:
    """A known field must hold its own shape. Any other `cc_` field may hold one short tag of
    plain words. Prose and credential-shaped values stay in the guardrail scan."""
    value_pattern: Final = _CLAUDE_CODE_BILLING_FIELD_VALUES.get(key, _CLAUDE_CODE_TAG_RE)
    is_known_or_tag_key: Final = key in _CLAUDE_CODE_BILLING_FIELD_VALUES or (
        key.startswith("cc_") and _CLAUDE_CODE_TAG_RE.fullmatch(key) is not None
    )
    return is_known_or_tag_key and value_pattern.fullmatch(value) is not None


def is_claude_code_billing_header(text: object, *, only_claude_code_fields: bool = False) -> bool:
    if not isinstance(text, str):
        return False
    fields: Final = _claude_code_billing_fields(text)
    if fields is None:
        return False
    keys: Final = frozenset(key for key, _ in fields)
    return _CLAUDE_CODE_BILLING_REQUIRED_KEYS <= keys and (
        not only_claude_code_fields
        or (len(keys) == len(fields) and all(_is_claude_code_billing_field(key, value) for key, value in fields))
    )


def is_billing_header(text: str) -> bool:
    return text.startswith(ANTHROPIC_BILLING_METADATA_PREFIX)


def is_malformed_billing_header(text: str) -> bool:
    """Text with the billing prefix that is not Claude Code's attribution. Vertex AI and Bedrock
    answer 400 to a system prompt that leads with it."""
    return is_billing_header(text) and not is_claude_code_billing_header(text.partition("\n")[0])


def is_claude_code_attribution_block(text: str) -> bool:
    """A system block that is Claude Code's own billing header, whose `cch` differs per conversation."""
    return is_billing_header(text) and not is_malformed_billing_header(text)


def claude_code_billing_header_text(system: object, *, only_claude_code_fields: bool = False) -> str | None:
    if isinstance(system, str):
        first_line: Final = system.partition("\n")[0]
        return (
            first_line
            if is_claude_code_billing_header(first_line, only_claude_code_fields=only_claude_code_fields)
            else None
        )
    blocks: Final = as_object_list(system)
    first_block: Final = as_str_mapping(blocks[0]) if blocks else None
    if first_block is None or first_block.get("type") != "text":
        return None
    first_text: Final = first_block.get("text")
    return (
        first_text
        if isinstance(first_text, str)
        and is_claude_code_billing_header(first_text, only_claude_code_fields=only_claude_code_fields)
        else None
    )


def system_without_claude_code_billing_header(
    system: object, *, only_claude_code_fields: bool = False
) -> str | list[object] | None:  # mutable-ok: translated API system blocks
    has_billing_header: Final = (
        claude_code_billing_header_text(system, only_claude_code_fields=only_claude_code_fields) is not None
    )
    if isinstance(system, str):
        return system.partition("\n")[2] if has_billing_header else system
    blocks: Final = as_object_list(system)
    if blocks is None:
        return None
    return list(blocks[1:] if has_billing_header else blocks)


def _claude_code_billing_texts(system: object) -> tuple[str, ...] | None:
    if isinstance(system, str):
        return (system,)
    blocks: Final = validated_object_list(system)
    if blocks is None:
        return None
    block_mappings: Final = tuple(validated_object_mapping(block) for block in blocks)
    if any(block is None for block in block_mappings):
        return None
    text_values: Final = tuple(
        block.get("text") for block in block_mappings if block is not None and block.get("type") == "text"
    )
    if len(text_values) != len(blocks) or any(not isinstance(text, str) for text in text_values):
        return None
    meaningful_text: Final = tuple(text for text in text_values if isinstance(text, str) and text.strip())
    return meaningful_text or None


def _is_claude_code_subagent_billing_system(system: object) -> bool:
    billing_texts: Final = _claude_code_billing_texts(system)
    if billing_texts is None:
        return False
    billing_fields: Final = tuple(
        fields for text in billing_texts if (fields := _claude_code_billing_fields(text)) is not None
    )
    if len(billing_fields) != len(billing_texts):
        return False
    subagent_values: Final = tuple(
        value for fields in billing_fields for key, value in fields if key == "cc_is_subagent"
    )
    return subagent_values == ("true",)


def is_claude_code_one_shot_subagent_request(
    messages: list[AllMessageValues],
    system: object,
    tools: object,
    user_agent: str | None,
) -> bool:
    only_message: Final = validated_object_mapping(messages[0]) if len(messages) == 1 else None
    return (
        user_agent is not None
        and is_claude_code_user_agent(user_agent)
        and not tools
        and only_message is not None
        and only_message.get("role") == "user"
        and _is_claude_code_subagent_billing_system(system)
    )


def _strip_bedrock_id_suffixes(model: str) -> str:
    """Reduce a full Bedrock model id to its base cost-map key by rewriting a
    dotted family version then peeling a trailing ``-vN:rev`` and ``-YYYYMMDD``
    in that order, so the real ``-<date>-v1:0`` shape (e.g.
    ``us.anthropic.claude-sonnet-4-6-20251101-v1:0``) resolves rather than only
    the date or version in isolation."""
    return _DATED_RELEASE_SUFFIX_RE.sub(
        "",
        _BEDROCK_VERSION_SUFFIX_RE.sub("", _DOTTED_VERSION_RE.sub(r"\1-\2", model)),
    )


_SERVER_OWNED_AUTH_HEADERS: Final = SpecialHeaders.litellm_credential_header_names()
_WIF_ELIGIBILITY_ATTR: Final = "_workload_identity_eligible"
_REQUEST_MAPPING: Final = TypeAdapter(dict[str, object])
_HeaderValue = TypeVar("_HeaderValue")


def without_caller_credential_headers(headers: Mapping[str, _HeaderValue]) -> Mapping[str, _HeaderValue]:
    """``headers`` minus every header that authenticates the caller to litellm.

    The deployment's own credential is applied on top of the result, so a caller-supplied
    credential must not survive into the upstream request: without this a minted federation
    Bearer travels beside the caller's own ``x-api-key``, and Anthropic sees two credentials.
    """
    return MappingProxyType(
        {name: value for name, value in headers.items() if name.lower() not in _SERVER_OWNED_AUTH_HEADERS}
    )


def config_allows_workload_identity(config: object) -> bool:
    """A federation token is an Anthropic-org credential and its exchange POSTs the workload's OIDC
    assertion to the deployment's own host, so eligibility is declared per class and read from that
    class's own ``__dict__``: a subclass written for another provider inherits nothing."""
    return type(config).__dict__.get(_WIF_ELIGIBILITY_ATTR, False) is True


def is_anthropic_oauth_key(value: str | None) -> bool:
    """Check if a value contains an Anthropic OAuth token (sk-ant-oat*)."""
    if value is None:
        return False
    # Handle both raw token and "Bearer <token>" format
    value = value.removeprefix("Bearer ")
    return value.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX)


ANTHROPIC_OAUTH_FORWARD_PROVIDERS: Final[frozenset[str]] = frozenset((LlmProviders.ANTHROPIC.value,))


def resolve_used_client_oauth_token(client_sent_oauth_token: object, custom_llm_provider: str | None) -> bool | None:
    if not isinstance(client_sent_oauth_token, bool):
        return None
    return client_sent_oauth_token and custom_llm_provider in ANTHROPIC_OAUTH_FORWARD_PROVIDERS


def _beta_header_values(side: str | Sequence[str] | None) -> tuple[str, ...]:
    if not side:
        return ()
    if isinstance(side, str):
        return (side,)
    return tuple(entry for entry in side if isinstance(entry, str))


def merge_anthropic_beta_headers(existing: str | Sequence[str] | None, new_beta: str | Sequence[str] | None) -> str:
    """Merge anthropic-beta header values, deduplicated and sorted.

    Either side may arrive as a list rather than a comma-separated string: the Skills surface
    accepted a list-valued header before it shared this helper, and callers still send one.
    """
    joined: Final = ",".join(_beta_header_values(existing) + _beta_header_values(new_beta))
    betas: Final = frozenset(b.strip() for b in joined.split(",") if b.strip())
    return ",".join(sorted(betas))


def supports_server_side_fallback(
    model: str, custom_llm_provider: str, model_info: Mapping[str, object] | None
) -> bool:
    declared: Final = None if model_info is None else model_info.get("supports_server_side_fallback")
    if isinstance(declared, bool):
        return declared
    return AnthropicModelInfo.supports_model_capability(model, "supports_server_side_fallback", custom_llm_provider)


def without_unsupported_server_side_fallback_beta(
    betas: Sequence[str],
    model: str,
    custom_llm_provider: str,
    model_info: Mapping[str, object] | None,
    drop_params: object,
) -> tuple[str, ...]:
    fallback_beta: Final = ANTHROPIC_BETA_HEADER_VALUES.SERVER_SIDE_FALLBACK_2026_06_01.value
    if (
        fallback_beta not in betas
        or not drops_unsupported_params(drop_params)
        or supports_server_side_fallback(model, custom_llm_provider, model_info)
    ):
        return tuple(betas)
    litellm.verbose_logger.warning(DROP_SERVER_SIDE_FALLBACK_BETA_WARNING, fallback_beta, model)
    return tuple(beta for beta in betas if beta != fallback_beta)


def anthropic_oauth_token_from_header(value: object) -> str | None:
    if isinstance(value, str) and value.startswith(f"Bearer {ANTHROPIC_OAUTH_TOKEN_PREFIX}"):
        return value.removeprefix("Bearer ")
    return None


def optionally_handle_anthropic_oauth(headers: dict, api_key: str | None) -> tuple[dict, str | None]:
    """
    Handle Anthropic OAuth token detection and header setup.

    If an OAuth token is detected in the Authorization header (any casing),
    extracts it and sets the required OAuth headers.

    Args:
        headers: Request headers dict
        api_key: Current API key (may be None)

    Returns:
        Tuple of (updated headers, api_key)
    """
    # Check Authorization header (passthrough / forwarded requests)
    auth_header: Final = next((value for name, value in headers.items() if name.lower() == "authorization"), "")
    oauth_token: Final = anthropic_oauth_token_from_header(_DECODED_JSON.validate_python(auth_header))
    if oauth_token is not None:
        api_key = oauth_token
        for name in tuple(
            header_name for header_name in headers if header_name.lower() in ("x-api-key", "authorization")
        ):
            headers.pop(name)
        headers["authorization"] = auth_header
        headers["anthropic-beta"] = merge_anthropic_beta_headers(
            headers.get("anthropic-beta"), ANTHROPIC_OAUTH_BETA_HEADER
        )
        headers["anthropic-dangerous-direct-browser-access"] = "true"
        return headers, api_key
    # Check api_key directly (standard chat/completion flow)
    if api_key and api_key.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX):
        for name in tuple(header_name for header_name in headers if header_name.lower() == "x-api-key"):
            headers.pop(name)
        headers["authorization"] = f"Bearer {api_key}"
        headers["anthropic-beta"] = merge_anthropic_beta_headers(
            headers.get("anthropic-beta"), ANTHROPIC_OAUTH_BETA_HEADER
        )
        headers["anthropic-dangerous-direct-browser-access"] = "true"
    return headers, api_key


class _EagerInputStreamingFunction(LiteLLMBaseModel):
    eager_input_streaming: StrictBool | None = None


class _EagerInputStreamingTool(LiteLLMBaseModel):
    eager_input_streaming: StrictBool | None = None
    function: _EagerInputStreamingFunction | None = None


def eager_input_streaming_flag(tool: object) -> bool | None:
    try:
        parsed: Final = _EagerInputStreamingTool.model_validate(tool)
    except ValidationError as error:
        if isinstance(tool, Mapping):
            raise UnsupportedParamsError(message="eager_input_streaming must be a boolean") from error
        return None
    if parsed.eager_input_streaming is not None:
        return parsed.eager_input_streaming
    return parsed.function.eager_input_streaming if parsed.function is not None else None


class AnthropicError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message,
        headers: httpx.Headers | None = None,
    ):
        super().__init__(status_code=status_code, message=message, headers=headers)


_MODEL_LIST_PAGE_CAP: Final = 20


def _litellm_params_str(litellm_params: Mapping[str, object] | None, key: str) -> str | None:
    value: Final = litellm_params.get(key) if litellm_params is not None else None
    return value if isinstance(value, str) else None


class _AnthropicModelListEntry(LiteLLMBaseModel):
    id: str


class _AnthropicModelsPage(LiteLLMBaseModel):
    data: Sequence[_AnthropicModelListEntry] = Field(default_factory=tuple)
    has_more: bool = False
    last_id: str | None = None


def _sanitized_anthropic_error(response: httpx.Response, detail: str | None = None) -> str:
    """A provider error detail built only from structured fields, never ``response.text``
    verbatim: the raw body is untrusted content the caller of ``/v1/models`` did not ask for
    and should not have echoed back to it wholesale."""
    if detail is not None:
        return f"HTTP {response.status_code}: {detail}"
    try:
        body: Final = _DECODED_JSON.validate_python(response.json())
    except ValueError:
        return f"HTTP {response.status_code}"
    error: Final = body.get("error") if isinstance(body, dict) else None
    message: Final = error.get("message") if isinstance(error, dict) else None
    return f"HTTP {response.status_code}: {message}" if isinstance(message, str) else f"HTTP {response.status_code}"


def _fetch_anthropic_models_page(
    api_base: str, headers: Mapping[str, str], after_id: str | None
) -> _AnthropicModelsPage:
    # after_id rides the URL because the client mutates the params mapping it is handed,
    # which a read-only one cannot support
    query: Final = f"?after_id={quote(after_id)}" if after_id else ""
    response: Final = litellm.module_level_client.get(
        url=f"{join_api_base(api_base, 'v1/models')}{query}",
        headers=headers,
        follow_redirects=False,
    )
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError:
        raise Exception(f"Failed to fetch models from Anthropic. {_sanitized_anthropic_error(response)}") from None
    try:
        return _AnthropicModelsPage.model_validate(response.json())
    except ValueError as e:
        raise Exception(
            f"Failed to fetch models from Anthropic. {_sanitized_anthropic_error(response, detail=str(e))}"
        ) from None


def _fetch_anthropic_model_ids(
    api_base: str, headers: Mapping[str, str], after_id: str | None, pages_left: int
) -> tuple[str, ...]:
    collected: tuple[str, ...] = ()  # rebind-ok: accumulates one page of ids per iteration
    cursor: str | None = after_id  # rebind-ok: advances to each page's last_id
    for _ in range(max(pages_left, 0)):
        page = _fetch_anthropic_models_page(api_base, headers, cursor)
        collected += tuple(entry.id for entry in page.data)
        if not page.has_more or page.last_id is None:
            return collected
        cursor = page.last_id
    raise Exception(f"Anthropic /v1/models did not terminate within {_MODEL_LIST_PAGE_CAP} pages.")


def _numeric_budget_tokens(budget_tokens: object) -> int | None:
    if isinstance(budget_tokens, bool):
        return None
    if isinstance(budget_tokens, (int, float)):
        return int(budget_tokens)
    if not isinstance(budget_tokens, str):
        return None
    try:
        return int(budget_tokens)
    except ValueError:
        return None


def _legacy_budget_tokens(budget_tokens: object, *, drop_params: bool) -> int | DroppedThinkingBudget:
    if (numeric := _numeric_budget_tokens(budget_tokens)) is not None:
        return numeric
    if drop_params or litellm.drop_params is True:
        return DroppedThinkingBudget(budget_tokens)
    raise non_numeric_thinking_budget_error(budget_tokens)


class AnthropicModelInfo(BaseLLMModelInfo):
    _workload_identity_eligible: ClassVar[bool] = True

    def is_cache_control_set(self, messages: list[AllMessageValues]) -> bool:
        """
        Return if {"cache_control": ..} in message content block

        Used to check if anthropic prompt caching headers need to be set.
        """
        for message in messages:
            if message.get("cache_control", None) is not None:
                return True
            _message_content = message.get("content")
            if _message_content is not None and isinstance(_message_content, list):
                for content in _message_content:
                    if isinstance(content, dict) and "cache_control" in content:
                        return True

        return False

    def is_file_id_used(self, messages: list[AllMessageValues]) -> bool:
        """
        Return if {"source": {"type": "file", "file_id": ..}} in message content block
        """
        file_ids: Final = get_file_ids_from_messages(messages)
        return len(file_ids) > 0

    def is_thinking_display_updates_used(self, thinking: object) -> bool:
        match thinking:
            case {"type": "adaptive" | "enabled", "display": "updates"}:
                return True
            case _:
                return False

    def thinking_betas(self, thinking: object) -> tuple[str, ...]:
        return (
            *(
                (ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,)
                if self.is_thinking_display_updates_used(thinking)
                else ()
            ),
            *(
                (ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,)
                if isinstance(thinking, dict) and "block_binding" in thinking
                else ()
            ),
        )

    def is_mid_conversation_tool_change_used(self, messages: Sequence[object]) -> bool:
        for message in messages:
            if message_field(message, "role") != "system":
                continue
            for block in parts_of(message_field(message, "content")):
                if (
                    message_field(block, "type") in ("tool_addition", "tool_removal")
                    and message_field(message_field(block, "tool"), "type") == "tool_reference"
                ):
                    return True
        return False

    def is_mid_conversation_output_config_used(self, messages: list[AllMessageValues]) -> bool:
        """
        Return if "output_config" is in a message
        """
        return any("output_config" in message for message in messages)

    def sends_mcp_toolsets(self) -> bool:
        return True

    def is_mcp_server_used(self, mcp_servers: list[AnthropicMcpServerTool] | None) -> bool:
        if mcp_servers is None:
            return False
        if mcp_servers:
            return True
        return False

    def is_computer_tool_used(self, tools: list[AllAnthropicToolsValues] | None) -> str | None:
        """Returns the computer tool version if used, e.g. 'computer_20250124' or None"""
        if tools is None:
            return None
        for tool in tools:
            if "type" in tool and tool["type"].startswith("computer_"):
                return tool["type"]
        return None

    def is_web_search_tool_used(self, tools: list[AllAnthropicToolsValues] | None) -> bool:
        """Returns True if web_search tool is used"""
        if tools is None:
            return False
        for tool in tools:
            if "type" in tool and tool["type"].startswith(ANTHROPIC_HOSTED_TOOLS.WEB_SEARCH.value):
                return True
        return False

    def is_pdf_used(self, messages: list[AllMessageValues]) -> bool:
        """
        Set to true if media passed into messages.

        """
        for message in messages:
            if "content" in message and message["content"] is not None and isinstance(message["content"], list):
                for content in message["content"]:
                    if isinstance(content, dict) and "type" in content and content["type"] != "text":
                        return True
        return False

    def is_tool_search_used(self, tools: Sequence[Mapping[str, object]] | None) -> bool:
        """
        Check if tool search tools are present in the tools list.
        """
        if not tools:
            return False

        for tool in tools:
            tool_type = tool.get("type", "")
            if tool_type in [
                "tool_search_tool_regex_20251119",
                "tool_search_tool_bm25_20251119",
            ]:
                return True
        return False

    def is_programmatic_tool_calling_used(self, tools: Sequence[Mapping[str, object]] | None) -> bool:
        """
        Check if programmatic tool calling is being used (tools with allowed_callers field).

        Returns True if any tool has allowed_callers containing 'code_execution_20250825'.
        """
        if not tools:
            return False

        for tool in tools:
            # Check top-level allowed_callers
            allowed_callers = tool.get("allowed_callers", None)
            if allowed_callers and isinstance(allowed_callers, list):
                if "code_execution_20250825" in allowed_callers:
                    return True

            # Check function.allowed_callers for OpenAI format tools
            function = tool.get("function", {})
            if isinstance(function, dict):
                function_allowed_callers = function.get("allowed_callers", None)
                if function_allowed_callers and isinstance(function_allowed_callers, list):
                    if "code_execution_20250825" in function_allowed_callers:
                        return True

        return False

    def is_input_examples_used(self, tools: Sequence[Mapping[str, object]] | None) -> bool:
        """
        Check if input_examples is being used in any tools.

        Returns True if any tool has input_examples field.
        """
        if not tools:
            return False

        for tool in tools:
            # Check top-level input_examples
            input_examples = tool.get("input_examples", None)
            if input_examples and isinstance(input_examples, list) and len(input_examples) > 0:
                return True

            # Check function.input_examples for OpenAI format tools
            function = tool.get("function", {})
            if isinstance(function, dict):
                function_input_examples = function.get("input_examples", None)
                if (
                    function_input_examples
                    and isinstance(function_input_examples, list)
                    and len(function_input_examples) > 0
                ):
                    return True

        return False

    def is_eager_input_streaming_used(self, tools: Sequence[object] | None) -> bool:
        return any(eager_input_streaming_flag(tool) is True for tool in tools or ())

    @staticmethod
    def _supports_sampling_params(model: str) -> bool:
        """Claude 4.7+ (Opus 4.7/4.8, Fable 5) removed sampling params: the API
        rejects ``top_p``, ``top_k``, and any ``temperature`` other than 1 with
        a 400 ("`temperature` is deprecated for this model").

        Driven by the ``supports_sampling_params`` flag in the model map; the
        name check remains only as a fallback for provider-routed ids whose
        map entries predate the flag."""
        flag: Final = AnthropicModelInfo._get_model_capability(model, "supports_sampling_params")
        if flag is not None:
            return flag
        model_lower: Final = model.lower()
        return not any(
            v in model_lower
            for v in (
                "fable",
                "opus-4-7",
                "opus_4_7",
                "opus-4.7",
                "opus_4.7",
                "opus-4-8",
                "opus_4_8",
                "opus-4.8",
                "opus_4.8",
            )
        )

    @staticmethod
    def _apply_sampling_param(
        optional_params: dict[str, object],
        model: str,
        param: str,
        value: object,
        drop_params: bool,
        output_key: str,
    ) -> None:
        """Forward ``temperature``/``top_p``/``top_k`` to
        ``optional_params[output_key]`` unless the model removed sampling
        params, in which case drop the param (with drop_params) or raise a
        clean client-side 400."""
        if AnthropicModelInfo._supports_sampling_params(model) or (param == "temperature" and value == 1):
            optional_params[output_key] = value
        elif not (litellm.drop_params or drop_params):
            supported_hint: Final = "Only temperature=1 is supported. " if param == "temperature" else ""
            raise litellm.utils.UnsupportedParamsError(
                message=(f"{model} does not support {param}={value}. {supported_hint}{DROP_UNSUPPORTED_PARAMS_HINT}"),
                status_code=400,
            )

    @classmethod
    def apply_sampling_param(
        cls,
        optional_params: dict[str, object],  # mutable-ok: mirrors override contract
        model: str,
        param: str,
        value: object,
        drop_params: bool,
        output_key: str,
    ) -> None:
        return cls._apply_sampling_param(optional_params, model, param, value, drop_params, output_key)

    @staticmethod
    def forced_tool_use_unsupported(model: str) -> bool:
        return AnthropicModelInfo._get_model_capability(model, "supports_forced_tool_use") is False

    @staticmethod
    def forced_tool_use_downgraded(model: str, drop_params: bool) -> bool:
        """True when the model map flags the model with
        ``supports_forced_tool_use: false`` (Fable 5.1 / Mythos 5.1 400 on
        ``any``/``tool``) and ``drop_params`` asks for the ``auto`` downgrade;
        raises a clean client-side 400 for such models without ``drop_params``."""
        if not AnthropicModelInfo.forced_tool_use_unsupported(model):
            return False
        if not (litellm.drop_params or drop_params):
            raise litellm.utils.UnsupportedParamsError(
                message=(
                    f"{model} does not support forced tool use (tool_choice='required' or a named tool). "
                    "Use tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
                    "`litellm.drop_params = True` to downgrade to 'auto' automatically."
                ),
                status_code=400,
            )
        litellm.verbose_logger.warning(DROP_FORCED_TOOL_CHOICE_WARNING, model)
        return True

    @staticmethod
    def _apply_forced_tool_choice(
        model: str,
        tool_choice: AnthropicMessagesToolChoice,
        drop_params: bool,
    ) -> AnthropicMessagesToolChoice:
        if tool_choice["type"] not in ("any", "tool"):
            return tool_choice
        if not AnthropicModelInfo.forced_tool_use_downgraded(model, drop_params):
            return tool_choice
        disable_parallel: Final = tool_choice.get("disable_parallel_tool_use")
        if disable_parallel is None:
            return AnthropicMessagesToolChoice(type="auto")
        return AnthropicMessagesToolChoice(type="auto", disable_parallel_tool_use=disable_parallel)

    @staticmethod
    def _strip_version_suffix(model: str) -> str:
        at: Final = model.rfind("@")
        if at > 0:
            return model[:at]
        return model

    @staticmethod
    def _model_map_lookup_candidates(model: str) -> list[str]:
        """Model-map keys to try for ``model``: the id itself, the same id with a
        bedrock/vertex routing prefix removed, the Bedrock base model, and each of
        those normalized by stripping a Bedrock version suffix (``-v1:0`` fully or
        just the ``:0`` inference-profile minor), stripping a dated-release suffix
        (``-20260205``), or rewriting a dotted family version to hyphens
        (``4.6`` -> ``4-6``). Lets any reasonable alias (e.g.
        ``bedrock/invoke/global.anthropic.claude-opus-4-7-v1:0``,
        ``claude-sonnet-4-6-20260219`` or ``claude-sonnet-4.6``) resolve to its base
        cost-map entry so the capability flag on that entry stays authoritative."""
        prefixes: Final = (
            "bedrock/converse/",
            "bedrock/invoke/",
            "bedrock/",
            "vertex_ai/",
        )
        deprefixed: Final = tuple(model[len(p) :] for p in prefixes if model.startswith(p))
        try:
            from litellm.llms.bedrock.common_utils import BedrockModelInfo

            base = BedrockModelInfo.get_base_model(model)
        except Exception:
            base = None
        bedrock_base: Final = (base, f"bedrock/{base}") if base else ()
        primary: Final = (model, *deprefixed, *bedrock_base)
        normalized: Final = tuple(
            stripped
            for cand in primary
            for stripped in (
                _BEDROCK_VERSION_SUFFIX_RE.sub("", cand),
                _INFERENCE_PROFILE_MINOR_RE.sub("", cand),
                _DATED_RELEASE_SUFFIX_RE.sub("", cand),
                _DOTTED_VERSION_RE.sub(r"\1-\2", cand),
                _strip_bedrock_id_suffixes(cand),
                AnthropicModelInfo._strip_version_suffix(cand),
            )
        )
        return list(dict.fromkeys((*primary, *normalized)))

    @staticmethod
    def _get_model_capability(model: str, key: str) -> bool | None:
        """Read boolean capability ``key`` from the model map, or None when
        no entry declares it."""
        from litellm.utils import get_bundled_model_cost_map

        try:
            candidates: Final = AnthropicModelInfo._model_map_lookup_candidates(model)
            for model_cost in (litellm.model_cost, get_bundled_model_cost_map()):
                for cand in candidates:
                    value = model_cost.get(cand, {}).get(key)
                    if isinstance(value, bool):
                        return value
        except Exception:
            pass
        return None

    @staticmethod
    def is_catalog_model(model: str, custom_llm_provider: str) -> bool:
        from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
        from litellm.utils import get_bundled_model_cost_map

        bundled: Final = get_bundled_model_cost_map()
        loaded: Final = GetModelCostMap.loaded_model_cost_map()
        bare: Final = AnthropicModelInfo._model_map_lookup_candidates(model)
        keys: Final = (*bare, *(AnthropicModelInfo._host_model_map_key(cand, custom_llm_provider) for cand in bare))
        return any(key in bundled or key in loaded for key in keys)

    @staticmethod
    def states_effort_support(model: str, custom_llm_provider: str, litellm_params: object) -> bool:
        from litellm.utils import deployment_model_info

        deployment: Final = deployment_model_info(litellm_params) or {}
        names: Final = tuple(dict.fromkeys((model, f"{custom_llm_provider}/{model}")))
        return (
            any(isinstance(deployment.get(key), bool) for key in EFFORT_CAPABILITY_KEYS)
            or any(
                AnthropicModelInfo._get_model_capability(name, key) is not None
                for name, key in product(names, EFFORT_CAPABILITY_KEYS)
            )
            or any(
                AnthropicModelInfo._get_provider_resolved_capability(model, key, custom_llm_provider) is not None
                for key in EFFORT_CAPABILITY_KEYS
            )
        )

    @staticmethod
    def is_mapped_model(model: str) -> bool:
        from litellm.utils import get_bundled_model_cost_map

        bundled: Final = get_bundled_model_cost_map()
        return any(
            cand in litellm.model_cost or cand in bundled
            for cand in AnthropicModelInfo._model_map_lookup_candidates(model)
        )

    @staticmethod
    def _get_exact_model_capability(model: str, key: str) -> bool | None:
        """Read boolean capability ``key`` from the exact model-map entry only.

        Unlike ``_get_model_capability``, does not walk stripped provider aliases.
        Use when a feature is tied to a specific host (e.g. Anthropic API fast mode).
        """
        value: Final = litellm.model_cost.get(model, {}).get(key)
        return value if isinstance(value, bool) else None

    @staticmethod
    def _host_model_map_key(model: str, custom_llm_provider: str | None) -> str:
        if custom_llm_provider in (None, "anthropic") or model.startswith(f"{custom_llm_provider}/"):
            return model
        return f"{custom_llm_provider}/{model}"

    @staticmethod
    def supports_fast_mode(model: str, custom_llm_provider: str) -> bool:
        return (
            custom_llm_provider in FIRST_PARTY_ANTHROPIC_API_PROVIDERS
            and AnthropicModelInfo._get_exact_model_capability(
                AnthropicModelInfo._host_model_map_key(model, custom_llm_provider), "supports_fast_mode"
            )
            is True
        )

    @staticmethod
    def _get_provider_resolved_capability(model: str, key: str, custom_llm_provider: str) -> bool | None:
        """Resolve boolean capability ``key`` for ``model`` under the caller's provider.

        Returns the flag when the provider-aware lookup resolves ``model`` to an
        entry (or fallback rule) that sets it explicitly, and ``None`` when the
        model does not resolve under that provider or the resolved entry has no
        opinion on ``key``.
        """
        from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
        from litellm.utils import get_model_info_helper

        try:
            resolved_model, resolved_provider = resolve_model_and_provider_for_metadata(
                model=model, custom_llm_provider=custom_llm_provider
            )
            value: Final = get_model_info_helper(model=resolved_model, custom_llm_provider=resolved_provider).get(key)
        except Exception:  # noqa: BLE001  # _get_model_info_helper raises bare Exception for unmapped models
            return None
        return value if isinstance(value, bool) else None

    @staticmethod
    def _supports_model_capability(model: str, key: str, custom_llm_provider: str) -> bool:
        """Check a boolean capability ``key`` in the model map under the caller's provider.

        The provider-aware lookup is authoritative when it resolves an explicit flag,
        so ``key: false`` on the provider-namespaced entry wins over every fallback.
        Otherwise ``_supports_factory``'s provider-level fallbacks and the raw
        model-map walk remain as backstops for alias forms the lookup misses.
        """
        from litellm.utils import supports_factory

        resolved: Final = AnthropicModelInfo._get_provider_resolved_capability(model, key, custom_llm_provider)
        if resolved is not None:
            return resolved
        try:
            if supports_factory(
                model=model,
                custom_llm_provider=custom_llm_provider,
                key=key,
            ):
                return True
        except Exception:
            pass
        return AnthropicModelInfo._get_model_capability(model, key) is True

    @classmethod
    def supports_model_capability(
        cls,
        model: str,
        key: str,
        custom_llm_provider: str,
    ) -> bool:
        return cls._supports_model_capability(model, key, custom_llm_provider)

    @staticmethod
    def _is_adaptive_thinking_model(model: str, custom_llm_provider: str) -> bool:
        """Whether ``model`` uses adaptive thinking (``output_config.effort``).

        The model cost map is authoritative: an explicit ``supports_adaptive_thinking``
        entry resolved under ``custom_llm_provider``, or a ``fallback_generalizations``
        rule for unknown Claude models. The version gate (>= 4.6, including
        provider-prefixed Bedrock/Vertex ids that map to no exact entry) lives entirely
        in that declarative rule, not here.
        """
        return AnthropicModelInfo._supports_model_capability(model, "supports_adaptive_thinking", custom_llm_provider)

    @classmethod
    def is_adaptive_thinking_model(
        cls,
        model: str,
        custom_llm_provider: str,
    ) -> bool:
        return cls._is_adaptive_thinking_model(model, custom_llm_provider)

    @staticmethod
    def _is_always_on_thinking_model(model: str, custom_llm_provider: str) -> bool:
        """Whether ``model`` always thinks and rejects ``thinking.type=disabled``
        (Fable 5 / Mythos 5 generation). The model cost map is authoritative: an
        explicit ``thinking_always_on`` entry resolved under ``custom_llm_provider``,
        or a ``fallback_generalizations`` rule for unmapped ids of those families.
        """
        return AnthropicModelInfo._supports_model_capability(model, "thinking_always_on", custom_llm_provider)

    @staticmethod
    def thinks_by_default(model: str, custom_llm_provider: str) -> bool:
        return AnthropicModelInfo._is_always_on_thinking_model(
            model, custom_llm_provider
        ) or AnthropicModelInfo._supports_model_capability(model, "thinking_on_by_default", custom_llm_provider)

    @staticmethod
    def thinks_unless_disabled(model: str, custom_llm_provider: str) -> bool:
        return not AnthropicModelInfo._is_always_on_thinking_model(
            model, custom_llm_provider
        ) and AnthropicModelInfo._supports_model_capability(model, "thinking_on_by_default", custom_llm_provider)

    @staticmethod
    def will_think(model: str, custom_llm_provider: str, request_params: Mapping[str, object]) -> bool:
        if AnthropicModelInfo._is_always_on_thinking_model(model, custom_llm_provider):
            return True
        match request_params:
            case {"thinking": True | {"type": "enabled" | "adaptive"}}:
                return True
            case {"reasoning_effort": effort} if effort is not None and effort != "none":
                return True
            case {"thinking": {"type": "disabled"}} | {"reasoning_effort": "none"}:
                return False
            case _:
                return AnthropicModelInfo.thinks_by_default(model, custom_llm_provider)

    @staticmethod
    def response_format_tool_can_be_forced(
        model: str, custom_llm_provider: str, request_params: Mapping[str, object]
    ) -> bool:
        return not AnthropicModelInfo.forced_tool_use_unsupported(model) and not AnthropicModelInfo.will_think(
            model, custom_llm_provider, request_params
        )

    @staticmethod
    def _supports_legacy_thinking(model: str, custom_llm_provider: str) -> bool:
        """Whether ``model`` is an adaptive-thinking model that still accepts legacy
        ``thinking.type=enabled`` with ``budget_tokens`` (the Claude 4.6 family).
        The model cost map is authoritative: an explicit ``supports_legacy_thinking``
        entry resolved under ``custom_llm_provider``, or a ``fallback_generalizations``
        rule for unmapped 4.6 ids. Absent flag means the model rejects the legacy shape.
        """
        return AnthropicModelInfo._supports_model_capability(model, "supports_legacy_thinking", custom_llm_provider)

    @staticmethod
    def always_on_thinking_off_param(
        model: str, custom_llm_provider: str, requested: str, drop_params: bool, llm_provider: str
    ) -> AnthropicThinkingParam | None:
        if AnthropicModelInfo.supports_model_capability(model, "supports_between_tools_thinking", custom_llm_provider):
            return AnthropicThinkingParam(type="between_tools")
        if drop_params or litellm.drop_params:
            return None
        raise litellm.exceptions.BadRequestError(
            message=(
                f"{model} does not support {requested}. This model cannot disable thinking. "
                "To drop unsupported params, set `litellm.drop_params = True`, "
                "or `drop_params: true` under `litellm_settings` in the proxy config."
            ),
            model=model,
            llm_provider=llm_provider,
        )

    @staticmethod
    def ignores_disabled_thinking(thinking: Mapping[str, object] | None, model: str, custom_llm_provider: str) -> bool:
        return (
            thinking is not None
            and thinking.get("type") == "disabled"
            and AnthropicModelInfo._is_always_on_thinking_model(model, custom_llm_provider)
            and not AnthropicModelInfo.supports_model_capability(
                model, "supports_between_tools_thinking", custom_llm_provider
            )
        )

    @staticmethod
    def map_disabled_thinking(
        model: str,
        optional_params: MutableMapping[str, object],  # mutable-ok: in-place out-param, as in _maybe_drop_speed_param
        custom_llm_provider: str,
        deployment_capabilities: Container[str] = frozenset(),
    ) -> None:
        thinking: Final = optional_params.get("thinking")
        if not isinstance(thinking, dict) or thinking.get("type") != "disabled":
            return
        if "thinking_always_on" not in deployment_capabilities and not AnthropicModelInfo._is_always_on_thinking_model(
            model, custom_llm_provider
        ):
            return
        if "supports_between_tools_thinking" in deployment_capabilities or AnthropicModelInfo.supports_model_capability(
            model, "supports_between_tools_thinking", custom_llm_provider
        ):
            optional_params["thinking"] = AnthropicThinkingParam(type="between_tools")  # rebind-ok: in-place out-param
            return
        litellm.verbose_logger.warning(DROP_DISABLED_THINKING_WARNING, model)
        optional_params.pop("thinking", None)

    @staticmethod
    def translate_legacy_thinking_for_adaptive_model(
        model: str,
        optional_params: MutableMapping[str, object],  # mutable-ok: in-place out-param like the sibling helpers
        custom_llm_provider: str,
        drop_params: bool,
    ) -> None:
        dropped: Final = AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model_silently(
            model=model,
            optional_params=optional_params,
            custom_llm_provider=custom_llm_provider,
            drop_params=drop_params,
        )
        if dropped is not None:
            dropped.warn(model)

    @staticmethod
    def translate_legacy_thinking_for_adaptive_model_silently(
        model: str,
        optional_params: MutableMapping[str, object],  # mutable-ok: in-place out-param like the sibling helpers
        custom_llm_provider: str,
        drop_params: bool,
    ) -> DroppedThinkingBudget | None:
        """Translate legacy ``thinking.type=enabled`` to adaptive for the
        adaptive-thinking models that reject it (4.7+ and the 5 families).
        Models flagged ``supports_legacy_thinking`` (the 4.6 family) accept the
        legacy shape natively, so it is forwarded verbatim and the caller's
        ``budget_tokens`` cap keeps applying. Caller-provided
        ``output_config.effort`` is never overridden.
        """
        if not AnthropicModelInfo._is_adaptive_thinking_model(model, custom_llm_provider):
            return None
        if AnthropicModelInfo._supports_legacy_thinking(model, custom_llm_provider):
            return None
        thinking: Final = validated_object_mapping(optional_params.get("thinking"))
        if thinking is None or thinking.get("type") != "enabled":
            return None

        budget_tokens: Final = _legacy_budget_tokens(thinking.get("budget_tokens", 0), drop_params=drop_params)
        optional_params["thinking"] = adaptive_thinking_from_legacy(thinking, custom_llm_provider, drop_params)
        if isinstance(budget_tokens, DroppedThinkingBudget):
            return budget_tokens
        effort: Final = AnthropicModelInfo._legacy_budget_to_effort(
            model=model, budget_tokens=budget_tokens, custom_llm_provider=custom_llm_provider
        )
        existing_output_config: Final = optional_params.get("output_config")
        optional_params["output_config"] = {
            "effort": effort,
            **(existing_output_config if isinstance(existing_output_config, dict) else MappingProxyType({})),
        }
        return None

    @staticmethod
    def adaptive_only_effort_from_legacy_budget(thinking: Mapping[object, object], drop_params: bool) -> str | None:
        budget_tokens: Final = _legacy_budget_tokens(thinking.get("budget_tokens", 0), drop_params=drop_params)
        if isinstance(budget_tokens, DroppedThinkingBudget):
            return None
        return _effort_for_budget(budget_tokens, takes_xhigh=True)

    @staticmethod
    def _legacy_budget_to_effort(model: str, budget_tokens: int, custom_llm_provider: str) -> str:
        return _effort_for_budget(
            budget_tokens,
            takes_xhigh=budget_tokens >= DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET
            and AnthropicModelInfo._supports_model_capability(
                model, "supports_xhigh_reasoning_effort", custom_llm_provider
            ),
        )

    def is_effort_used(
        self,
        optional_params: Mapping[str, object] | None,
        model: str | None = None,
        *,
        custom_llm_provider: str,
    ) -> bool:
        """
        Check if effort parameter is being used and requires a beta header.

        Returns True if effort-related parameters are present and
        the model requires the effort beta header. Claude 4.6+ models
        use output_config as a stable API feature — no beta header needed.
        """
        if not optional_params:
            return False

        # Claude 4.6+ models use output_config as a stable API feature — no beta header needed
        if model and self._is_adaptive_thinking_model(model, custom_llm_provider):
            return False

        # Check if reasoning_effort is provided for Claude Opus 4.5
        if model and ("opus-4-5" in model.lower() or "opus_4_5" in model.lower()):
            reasoning_effort: Final = optional_params.get("reasoning_effort")
            if reasoning_effort and isinstance(reasoning_effort, str):
                return True

        # Check if output_config is directly provided (for non-4.6 models)
        output_config: Final = optional_params.get("output_config")
        if output_config and isinstance(output_config, dict):
            effort: Final = output_config.get("effort")
            if effort and isinstance(effort, str):
                return True

        return False

    def is_code_execution_tool_used(self, tools: Sequence[Mapping[str, object]] | None) -> bool:
        """
        Check if code execution tool is being used.

        Returns True if any tool has type "code_execution_20250825".
        """
        if not tools:
            return False

        for tool in tools:
            tool_type = tool.get("type", "")
            if tool_type == "code_execution_20250825":
                return True
        return False

    def is_container_with_skills_used(self, optional_params: Mapping[str, object] | None) -> bool:
        """
        Check if container with skills is being used.

        Returns True if optional_params contains container with skills.
        """
        if not optional_params:
            return False

        container: Final = optional_params.get("container")
        if container and isinstance(container, dict):
            skills: Final = container.get("skills")
            if skills and isinstance(skills, list):
                return True
        return False

    def _get_user_anthropic_beta_headers(self, anthropic_beta_header: str | None) -> list[str] | None:
        if anthropic_beta_header is None:
            return None
        return anthropic_beta_header.split(",")

    def get_computer_tool_beta_header(self, computer_tool_version: str) -> str | None:
        """
        Get the appropriate beta header for a given computer tool version.

        Args:
            computer_tool_version: The computer tool version (e.g., 'computer_20250124', 'computer_20241022')

        Returns:
            The corresponding beta header string, or None for a version with no known beta
        """
        computer_tool_beta_mapping: Final = {
            "computer_20251124": "computer-use-2025-11-24",
            "computer_20250124": "computer-use-2025-01-24",
            "computer_20241022": "computer-use-2024-10-22",
        }
        return computer_tool_beta_mapping.get(computer_tool_version)

    def get_anthropic_beta_list(
        self,
        model: str,
        optional_params: Mapping[str, object] | None = None,
        computer_tool_used: str | None = None,
        prompt_caching_set: bool = False,
        file_id_used: bool = False,
        mcp_server_used: bool = False,
        *,
        custom_llm_provider: str,
        is_mid_conversation_output_config_used: bool = False,
        thinking: AnthropicThinkingParam | None = None,
        is_mid_conversation_tool_change_used: bool = False,
    ) -> list[str]:
        """
        Get list of common beta headers based on the features that are active.

        Returns:
            List of beta header strings
        """
        from litellm.types.llms.anthropic import ANTHROPIC_EFFORT_BETA_HEADER

        betas: Final[list[str]] = []

        # Detect features
        effort_used: Final = self.is_effort_used(optional_params, model, custom_llm_provider=custom_llm_provider)

        if effort_used:
            betas.append(ANTHROPIC_EFFORT_BETA_HEADER)  # effort-2025-11-24

        if computer_tool_used and (computer_tool_beta := self.get_computer_tool_beta_header(computer_tool_used)):
            betas.append(computer_tool_beta)

        # Anthropic no longer requires the prompt-caching beta header
        # Prompt caching now works automatically when cache_control is used in messages
        # Reference: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching

        if file_id_used:
            betas.append("files-api-2025-04-14")
            betas.append("code-execution-2025-05-22")

        if mcp_server_used:
            betas.append("mcp-client-2025-04-04")

        if is_mid_conversation_output_config_used:
            betas.append(ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER)

        tool_change_betas: Final = (
            (ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,) if is_mid_conversation_tool_change_used else ()
        )
        return list(set(betas).union(self.thinking_betas(thinking), tool_change_betas))

    @staticmethod
    def _make_api_key_auth_header(
        api_key: str, api_base: str | None, use_bearer_for_custom_base: bool = False
    ) -> Mapping[str, str]:
        if use_bearer_for_custom_base and (
            api_base and "api.anthropic.com" not in api_base and not api_key.startswith("sk-ant-")
        ):
            value: Final = api_key if api_key.startswith("Bearer ") else f"Bearer {api_key}"
            return {"authorization": value}
        return {"x-api-key": api_key}

    def _credential_headers(
        self,
        *,
        api_key: str | None,
        auth_token: str | None,
        api_base: str | None,
        use_bearer_for_custom_base: bool,
        wif_minted: bool,
        betas: set[str],  # mutable-ok: the caller's beta accumulator, appended to by the oauth tier
    ) -> Mapping[str, str]:
        """The credential tier walk: a consumer OAuth token, then ANTHROPIC_AUTH_TOKEN, then an api key.

        A server-minted federation token takes the same Bearer shape as a consumer OAuth token but is
        not browser-forwarded, so it does not get the direct-browser-access header.
        """
        if api_key and api_key.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX):
            betas.add(ANTHROPIC_OAUTH_BETA_HEADER)
            oauth_headers: Final = {"authorization": f"Bearer {api_key}"}
            if wif_minted:
                return oauth_headers
            return {**oauth_headers, "anthropic-dangerous-direct-browser-access": "true"}
        if auth_token and not api_key:
            return {"authorization": f"Bearer {auth_token}"}
        if api_key:
            return self._make_api_key_auth_header(api_key, api_base, use_bearer_for_custom_base)
        return {}

    def get_anthropic_headers(
        self,
        api_key: str | None = None,
        auth_token: str | None = None,
        anthropic_version: str | None = None,
        computer_tool_used: str | None = None,
        prompt_caching_set: bool = False,
        pdf_used: bool = False,
        file_id_used: bool = False,
        mcp_server_used: bool = False,
        web_search_tool_used: bool = False,
        tool_search_used: bool = False,
        programmatic_tool_calling_used: bool = False,
        input_examples_used: bool = False,
        effort_used: bool = False,
        is_vertex_request: bool = False,
        user_anthropic_beta_headers: list[str] | None = None,
        code_execution_tool_used: bool = False,
        container_with_skills_used: bool = False,
        api_base: str | None = None,
        use_bearer_for_custom_base: bool = False,
        is_mid_conversation_output_config_used: bool = False,
        thinking: AnthropicThinkingParam | None = None,
        is_mid_conversation_tool_change_used: bool = False,
        wif_minted: bool = False,
        beta_allowlist_provider: str | None = None,
        sends_mcp_toolsets: bool = True,
    ) -> dict[str, str]:
        betas: Final[set[str]] = set()
        forwarded_user_betas: Final = (
            user_anthropic_beta_headers or ()
            if beta_allowlist_provider is None
            else filter_and_transform_beta_headers(user_anthropic_beta_headers or [], beta_allowlist_provider)
        )
        # Anthropic no longer requires the prompt-caching beta header
        # Prompt caching now works automatically when cache_control is used in messages
        # Reference: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
        if computer_tool_used and (computer_tool_beta := self.get_computer_tool_beta_header(computer_tool_used)):
            betas.add(computer_tool_beta)
        # if pdf_used:
        #     betas.add("pdfs-2024-09-25")
        if file_id_used:
            betas.add("files-api-2025-04-14")
            betas.add("code-execution-2025-05-22")
        if mcp_server_used and not (sends_mcp_toolsets and selects_mcp_toolsets(forwarded_user_betas)):
            betas.add(ANTHROPIC_BETA_HEADER_VALUES.MCP_CLIENT_2025_04_04.value)
        # Tool search, programmatic tool calling, and input_examples all use the same beta header
        if tool_search_used or programmatic_tool_calling_used or input_examples_used:
            from litellm.types.llms.anthropic import ANTHROPIC_TOOL_SEARCH_BETA_HEADER

            betas.add(ANTHROPIC_TOOL_SEARCH_BETA_HEADER)

        # Effort parameter uses a separate beta header
        if effort_used:
            from litellm.types.llms.anthropic import ANTHROPIC_EFFORT_BETA_HEADER

            betas.add(ANTHROPIC_EFFORT_BETA_HEADER)

        # Code execution tool uses a separate beta header
        if code_execution_tool_used:
            betas.add("code-execution-2025-08-25")

        # Container with skills uses a separate beta header
        if container_with_skills_used:
            betas.add("skills-2025-10-02")

        if is_mid_conversation_output_config_used:
            betas.add(ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER)

        headers: Final = {
            "anthropic-version": anthropic_version or "2023-06-01",
            "accept": "application/json",
            "content-type": "application/json",
        }
        headers.update(
            self._credential_headers(
                api_key=api_key,
                auth_token=auth_token,
                api_base=api_base,
                use_bearer_for_custom_base=use_bearer_for_custom_base,
                wif_minted=wif_minted,
                betas=betas,
            )
        )

        if user_anthropic_beta_headers is not None:
            betas.update(user_anthropic_beta_headers)

        all_betas: Final = betas.union(
            self.thinking_betas(thinking),
            (ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,) if is_mid_conversation_tool_change_used else (),
        )

        # Don't send any beta headers to Vertex, except web search which is required
        if is_vertex_request is True:
            # Vertex AI requires web search beta header for web search to work
            if web_search_tool_used:
                headers["anthropic-beta"] = ANTHROPIC_BETA_HEADER_VALUES.WEB_SEARCH_2025_03_05.value
        elif len(all_betas) > 0:
            headers["anthropic-beta"] = ",".join(all_betas)

        return headers

    def _resolve_chat_auth(
        self,
        headers: dict[str, str],  # mutable-ok: the consumer OAuth tier updates the caller's headers
        model: str,
        params_mapping: Mapping[str, object] | None,
        api_key: str | None,
        api_base: str | None,
    ) -> tuple[Mapping[str, str], str | None, str | None, bool]:
        allows_wif: Final = config_allows_workload_identity(self)
        provider_token: Final = (
            provider_oauth_token(params_mapping, api_base=api_base, provider="anthropic", model=model)
            if params_mapping is not None and allows_wif
            else None
        )
        if provider_token is not None:
            return oauth_credential_free_headers(headers), None, provider_token, False

        _, oauth_key = optionally_handle_anthropic_oauth(headers=headers, api_key=api_key)
        configured_key: Final = AnthropicModelInfo.get_api_key(oauth_key)
        auth_token: Final = AnthropicModelInfo.get_auth_token() if configured_key is None else None
        if (configured_key is not None or auth_token is not None) and allows_wif:
            warn_if_static_credential_shadows_federation(params_mapping, model)
        wif_token: Final = (
            get_anthropic_wif_token(params_mapping, api_base, model)
            if configured_key is None and auth_token is None and allows_wif
            else None
        )
        resolved_api_key: Final = wif_token if wif_token is not None else configured_key
        if resolved_api_key is None and auth_token is None:
            raise litellm.AuthenticationError(
                message=(
                    "Missing Anthropic API Key - A call is being made to anthropic but no key is set either in the "
                    "environment variables or via params. Please set `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` "
                    "in your environment vars, or configure workload identity federation via "
                    "`ANTHROPIC_FEDERATION_RULE_ID`, `ANTHROPIC_ORGANIZATION_ID`, "
                    "`ANTHROPIC_SERVICE_ACCOUNT_ID` and "
                    "`ANTHROPIC_IDENTITY_TOKEN_FILE` (or `ANTHROPIC_IDENTITY_TOKEN`)"
                ),
                llm_provider="anthropic",
                model=model,
            )
        return headers, resolved_api_key, auth_token, wif_token is not None

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        params_mapping: Final = (
            _REQUEST_MAPPING.validate_python(litellm_params) if isinstance(litellm_params, dict) else None
        )
        configured_base: Final = params_mapping.get("api_base") if params_mapping is not None else None
        resolved_api_base: Final = (
            configured_base if api_base is None and isinstance(configured_base, str) else api_base
        )
        use_bearer_for_custom_base: Final = bool(
            params_mapping is not None and params_mapping.get("use_bearer_for_custom_base", False)
        )
        resolved_headers, resolved_api_key, auth_token, wif_minted = self._resolve_chat_auth(
            headers, model, params_mapping, api_key, resolved_api_base
        )
        tools: Final = optional_params.get("tools")
        prompt_caching_set: Final = self.is_cache_control_set(messages=messages)
        computer_tool_used: Final = self.is_computer_tool_used(tools=tools)
        mcp_server_used: Final = self.is_mcp_server_used(mcp_servers=optional_params.get("mcp_servers"))
        pdf_used: Final = self.is_pdf_used(messages=messages)
        file_id_used: Final = self.is_file_id_used(messages=messages)
        is_mid_conversation_output_config_used: Final = self.is_mid_conversation_output_config_used(messages=messages)
        web_search_tool_used: Final = self.is_web_search_tool_used(tools=tools)
        tool_search_used: Final = self.is_tool_search_used(tools=tools)
        programmatic_tool_calling_used: Final = self.is_programmatic_tool_calling_used(tools=tools)
        input_examples_used: Final = self.is_input_examples_used(tools=tools)
        effort_used = self.is_effort_used(optional_params=optional_params, model=model, custom_llm_provider="anthropic")
        code_execution_tool_used: Final = self.is_code_execution_tool_used(tools=tools)
        container_with_skills_used: Final = self.is_container_with_skills_used(optional_params=optional_params)
        beta_header: Final = resolved_headers.get("anthropic-beta")
        user_anthropic_beta_headers: Final = self._get_user_anthropic_beta_headers(
            anthropic_beta_header=beta_header if isinstance(beta_header, str) else None
        )
        anthropic_headers: Final = self.get_anthropic_headers(
            computer_tool_used=computer_tool_used,
            prompt_caching_set=prompt_caching_set,
            pdf_used=pdf_used,
            api_key=resolved_api_key,
            auth_token=auth_token,
            file_id_used=file_id_used,
            is_mid_conversation_output_config_used=is_mid_conversation_output_config_used,
            thinking=optional_params.get("thinking"),
            is_mid_conversation_tool_change_used=self.is_mid_conversation_tool_change_used(messages),
            web_search_tool_used=web_search_tool_used,
            is_vertex_request=optional_params.get("is_vertex_request", False),
            user_anthropic_beta_headers=user_anthropic_beta_headers,
            mcp_server_used=mcp_server_used,
            beta_allowlist_provider=resolve_beta_provider("anthropic", resolved_api_base),
            sends_mcp_toolsets=self.sends_mcp_toolsets(),
            tool_search_used=tool_search_used,
            programmatic_tool_calling_used=programmatic_tool_calling_used,
            input_examples_used=input_examples_used,
            effort_used=effort_used,
            code_execution_tool_used=code_execution_tool_used,
            container_with_skills_used=container_with_skills_used,
            api_base=resolved_api_base,
            use_bearer_for_custom_base=use_bearer_for_custom_base,
            wif_minted=wif_minted,
        )

        caller_headers: Final = without_caller_credential_headers(resolved_headers) if wif_minted else resolved_headers

        return {**caller_headers, **anthropic_headers}

    @staticmethod
    def resolve_anthropic_api_base(api_base: str | None = None) -> str:
        from litellm.secret_managers.main import get_secret_str

        return (
            api_base
            or get_secret_str("ANTHROPIC_API_BASE")
            or get_secret_str("ANTHROPIC_BASE_URL")
            or "https://api.anthropic.com"
        )

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        return AnthropicModelInfo.resolve_anthropic_api_base(api_base)

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        """An empty or whitespace-only key counts as unset: it can never authenticate anything, and
        treating it as set would silently outrank workload identity federation."""
        from litellm.secret_managers.main import get_secret_str, normalize_nonempty_secret_str

        return normalize_nonempty_secret_str(api_key) or normalize_nonempty_secret_str(
            get_secret_str("ANTHROPIC_API_KEY")
        )

    @staticmethod
    def get_auth_token(auth_token: str | None = None) -> str | None:
        """Get auth token from ANTHROPIC_AUTH_TOKEN env var.

        Unlike api_key (which uses X-Api-Key header), auth_token uses
        Authorization: Bearer header, matching the official Anthropic SDK behavior.
        """
        from litellm.secret_managers.main import get_secret_str, normalize_nonempty_secret_str

        return normalize_nonempty_secret_str(auth_token) or normalize_nonempty_secret_str(
            get_secret_str("ANTHROPIC_AUTH_TOKEN")
        )

    @staticmethod
    def get_auth_header(
        api_key: str | None = None,
        api_base: str | None = None,
        use_bearer_for_custom_base: bool = False,
        litellm_params: Mapping[str, object] | None = None,
        allow_workload_identity: bool = False,
    ) -> Mapping[str, str] | None:
        """Resolve Anthropic credentials and return the appropriate auth header dict.

        Checks ANTHROPIC_API_KEY first (-> x-api-key or Bearer depending on
        use_bearer_for_custom_base), then ANTHROPIC_AUTH_TOKEN (-> Authorization: Bearer),
        then workload identity federation (-> Authorization: Bearer with a minted
        sk-ant-oat01 token, honoring anthropic_* litellm_params when provided). Every
        Bearer built from an sk-ant-oat token carries the mandatory oauth anthropic-beta.
        Returns None if no credential source is available.
        """
        static_header: Final = AnthropicModelInfo._static_auth_header(api_key, api_base, use_bearer_for_custom_base)
        if static_header is not None:
            return static_header
        if not allow_workload_identity:
            return None
        wif_token: Final = get_anthropic_wif_token(litellm_params, api_base, "")
        if wif_token is not None:
            return AnthropicModelInfo._oauth_bearer_header(wif_token)
        return None

    @staticmethod
    async def aget_auth_header(
        api_key: str | None = None,
        api_base: str | None = None,
        use_bearer_for_custom_base: bool = False,
        litellm_params: Mapping[str, object] | None = None,
        allow_workload_identity: bool = False,
    ) -> Mapping[str, str] | None:
        """Async counterpart of get_auth_header: the WIF tier can block on a token
        exchange POST, so async callers await it off the event loop."""
        static_header: Final = AnthropicModelInfo._static_auth_header(api_key, api_base, use_bearer_for_custom_base)
        if static_header is not None:
            return static_header
        if not allow_workload_identity:
            return None
        wif_token: Final = await aget_anthropic_wif_token(litellm_params, api_base, "")
        if wif_token is not None:
            return AnthropicModelInfo._oauth_bearer_header(wif_token)
        return None

    @staticmethod
    def _static_auth_header(
        api_key: str | None,
        api_base: str | None,
        use_bearer_for_custom_base: bool,
    ) -> Mapping[str, str] | None:
        resolved_key: Final = AnthropicModelInfo.get_api_key(api_key)
        if resolved_key is not None:
            if is_anthropic_oauth_key(resolved_key):
                return AnthropicModelInfo._oauth_bearer_header(resolved_key)
            return AnthropicModelInfo._make_api_key_auth_header(resolved_key, api_base, use_bearer_for_custom_base)
        auth_token: Final = AnthropicModelInfo.get_auth_token()
        if auth_token is not None:
            return {"authorization": f"Bearer {auth_token}"}
        return None

    @staticmethod
    def _oauth_bearer_header(token: str) -> Mapping[str, str]:
        return {"authorization": f"Bearer {token}", "anthropic-beta": ANTHROPIC_OAUTH_BETA_HEADER}

    @staticmethod
    def get_base_model(model: str | None = None) -> str | None:
        return model.replace("anthropic/", "") if model else None

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        return self._list_models(api_key=api_key, api_base=api_base, litellm_params=None)

    def discover_models(
        self, litellm_params: Mapping[str, object] | None = None
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        """Live discovery for a configured deployment: unlike ``get_models``, this threads the
        full ``litellm_params`` into ``get_auth_header`` so a workload-identity-federation source
        configured on the deployment (rather than the environment) is honored, gated the same way
        every other Anthropic auth surface is via ``config_allows_workload_identity``."""
        return self._list_models(
            api_key=_litellm_params_str(litellm_params, "api_key"),
            api_base=_litellm_params_str(litellm_params, "api_base"),
            litellm_params=litellm_params,
        )

    def _list_models(
        self,
        *,
        api_key: str | None,
        api_base: str | None,
        litellm_params: Mapping[str, object] | None,
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        resolved_api_base: Final = AnthropicModelInfo.resolve_anthropic_api_base(api_base)
        auth_header: Final = AnthropicModelInfo.get_auth_header(
            api_key,
            resolved_api_base,
            litellm_params=litellm_params,
            allow_workload_identity=config_allows_workload_identity(self),
        )
        if auth_header is None:
            raise ValueError(
                "ANTHROPIC_API_BASE/ANTHROPIC_BASE_URL or ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN (or workload "
                "identity federation via ANTHROPIC_FEDERATION_RULE_ID/ANTHROPIC_ORGANIZATION_ID/"
                "ANTHROPIC_IDENTITY_TOKEN_FILE) is not set. Please set the environment variable, to query "
                "Anthropic's `/models` endpoint."
            )
        headers: Final = MappingProxyType({"anthropic-version": "2023-06-01", **auth_header})
        # /v1/models is appended below, so a base the operator already wrote as .../v1 or
        # .../v1/messages would otherwise be asked for /v1/v1/models.
        model_ids: Final = _fetch_anthropic_model_ids(
            anthropic_base_without_chat_suffix(resolved_api_base),
            headers,
            after_id=None,
            pages_left=_MODEL_LIST_PAGE_CAP,
        )
        return ["anthropic/" + model_id for model_id in model_ids]

    def get_token_counter(self) -> BaseTokenCounter | None:
        """
        Factory method to create an Anthropic token counter.

        Returns:
            AnthropicTokenCounter instance for this provider.
        """
        from litellm.llms.anthropic.count_tokens.token_counter import (
            AnthropicTokenCounter,
        )

        return AnthropicTokenCounter()


def _native_advisor_upstream(model: object, provider: object) -> str | None:
    if not isinstance(model, str):
        return None
    declared: Final = declared_provider(model, provider if isinstance(provider, str) else None)
    if declared is None:
        return model if inferred_provider(model) in ADVISOR_NATIVE_PROVIDERS else None
    return model.removeprefix(f"{declared}/") if declared in ADVISOR_NATIVE_PROVIDERS else None


def routed_advisor_deployments(
    registry: "RouterRegistry", advisor_model: str, request: Mapping[str, object]
) -> Sequence[Mapping[str, object]]:
    """The deployments the proxy router can send an advisor call to: the group it names for this caller, else
    the wildcard routes it matches, each with the settings the router merges into the call."""
    return _deployments_for_request(registry, advisor_model, request) or registry.deployments(
        advisor_model, source="wildcard", team_id=get_request_team_id(request)
    )


def _deployments_for_request(
    registry: "RouterRegistry", advisor_model: str, request: Mapping[str, object] | None
) -> Sequence[Mapping[str, object]]:
    """A name several teams own is ambiguous for an admin with no team, so it is left for the other lookups."""
    try:
        return registry.deployments(advisor_model, source="for_request", request=request or {})
    except litellm.exceptions.BadRequestError:
        return ()


def _shared_deployments(
    registry: "RouterRegistry", advisor_model: str, *, exact_name: bool = False
) -> Sequence[Mapping[str, object]]:
    """The deployments every team may use under ``advisor_model``, which a team's own model of that name hides.

    ``exact_name`` leaves out the ones an alias or a wildcard route of that name leads to.
    """
    from litellm.router_api import deployment_usable_by_team

    found: Final = (
        registry.deployments(advisor_model, source="all") if exact_name else registry.deployments(advisor_model)
    )
    return [deployment for deployment in found or () if deployment_usable_by_team(deployment, None)]


def _named_group_deployments(
    registry: "RouterRegistry", advisor_model: str, request: Mapping[str, object] | None
) -> Sequence[Mapping[str, object]]:
    """The model group named exactly ``advisor_model``, never the target of an alias of that name."""
    named: Final = registry.deployments(advisor_model, source="all", team_id=get_request_team_id(request))
    if named or advisor_model in (registry.aliases() or {}):
        return named
    return _deployments_for_request(registry, advisor_model, request)


def resolve_native_advisor_model(advisor_model: str, request: Mapping[str, object] | None = None) -> str:
    """The upstream model a proxy model group or wildcard route names for a native advisor tool.

    Anthropic runs the advisor itself, so it needs its own model id where the caller wrote a proxy model name.
    The name is looked up for the caller of ``request`` the way its ``model`` is, so a team's own deployments win
    and another team's are never used. A lookup whose matches Anthropic can't run is passed over for the next one,
    down to the deployments every team shares, and a routing group or a shared model of that exact name is read
    before the wildcard routes its name matches. Names the proxy router doesn't serve from an Anthropic deployment
    are returned as written, and so is a model id the model map lists under Anthropic unless a model group has
    exactly that name: an alias or a wildcard route never replaces it. A name that only looks like a Claude id is a
    proxy name like any other, and so is one written with a provider prefix, even when a deployment's
    ``litellm_provider`` has put that prefixed name in the model map.
    """
    llm_router: Final = attribute_or_none(sys.modules.get("litellm.proxy.proxy_server"), "llm_router")
    if llm_router is None:
        return advisor_model
    from litellm.router import Router

    if not isinstance(llm_router, Router):
        return advisor_model
    registry: Final = llm_router.registry()
    team_id: Final = get_request_team_id(request)
    lookups: Final = (
        (
            lambda: _named_group_deployments(registry, advisor_model, request),
            lambda: _shared_deployments(registry, advisor_model, exact_name=True) if team_id is not None else (),
        )
        if advisor_model in litellm.anthropic_models and declared_provider(advisor_model) is None
        else (
            lambda: _deployments_for_request(registry, advisor_model, request),
            lambda: registry.deployments(advisor_model, source="routing_groups"),
            lambda: _shared_deployments(registry, advisor_model, exact_name=True) if team_id is not None else (),
            lambda: registry.deployments(advisor_model, source="wildcard", team_id=team_id),
            lambda: registry.deployments(advisor_model, team_id=team_id) or (),
            lambda: _shared_deployments(registry, advisor_model) if team_id is not None else (),
        )
    )
    deployments: Final = chain.from_iterable(lookup() for lookup in lookups)
    params: Final = (as_str_mapping(deployment.get("litellm_params")) or {} for deployment in deployments)
    native: Final = (_native_advisor_upstream(entry.get("model"), entry.get("custom_llm_provider")) for entry in params)
    return next((model for model in native if model is not None), advisor_model)


def _with_resolved_native_advisor_model(tool: object, request: Mapping[str, object] | None) -> object:
    fields: Final = as_str_mapping(tool)
    if fields is None or fields.get("type") != ANTHROPIC_ADVISOR_TOOL_TYPE:
        return tool
    model: Final = fields.get("model")
    return {**fields, "model": resolve_native_advisor_model(model, request)} if isinstance(model, str) else tool


def with_resolved_native_advisor_models(tools: object, request: Mapping[str, object] | None = None) -> object:
    """``tools`` with each native advisor tool's proxy model name resolved for the caller of ``request``, whose
    ``metadata`` or ``litellm_metadata`` carries the team."""
    listed: Final = as_object_list(tools)
    return tools if listed is None else [_with_resolved_native_advisor_model(tool, request) for tool in listed]


def strip_advisor_blocks_from_messages(
    messages: list[_MessageT], replace_with_text: bool = False, drop_params: object = None, *, model: str
) -> list[_MessageT]:
    """
    Remove (or replace) server_tool_use (name='advisor') and advisor_tool_result blocks
    from assistant message content.

    Prevents Anthropic 400 invalid_request_error: if advisor_tool_result blocks
    exist in history but the advisor tool is not in the tools array, the API rejects
    the request. This happens when the user has removed the advisor tool for cost
    control or on a follow-up turn.

    Args:
        messages: Conversation history to process. A message that changes is returned as a copy.
        replace_with_text: When True, replace the advisor exchange with an
            <advisor_feedback> text block so the executor retains the semantic
            context of what the advisor said.  When False (default), strip silently.
        drop_params: The request's drop_params. When it is on, advisor blocks left without
            their pair (a non-string or unmatched id) are dropped too, otherwise they reach
            the provider as sent.
        model: The request's model, named in the warning a drop logs.
    """
    drops_unpaired: Final = drops_unsupported_params(drop_params)
    stripped: Final = [
        _message_without_advisor_blocks(message, replace_with_text, drops_unpaired) for message in messages
    ]
    dropped: Final = sum(unpaired for _, unpaired in stripped)
    if dropped and not in_unsent_transform():
        litellm.verbose_logger.warning(DROP_UNPAIRED_ADVISOR_BLOCKS_WARNING, dropped, model)
    return [message for message, _ in stripped]


def _message_without_advisor_blocks(
    message: _MessageT, replace_with_text: bool, drops_unpaired: bool
) -> tuple[_MessageT, int]:
    fields: Final = as_str_mapping(message)
    content: Final = as_object_list(fields.get("content")) if fields and fields.get("role") == "assistant" else None
    if not content:
        return message, 0
    positions: Final = [
        position
        for position, block in enumerate(content)
        if not isinstance(block, dict) or ("type" in block and block["type"] in _ADVISOR_BLOCK_TYPES)
    ]
    if not positions:
        return message, 0
    advisor_blocks: Final = [content[position] for position in positions]
    advisor_ids: Final = frozenset(filter(None, map(_advisor_use_id, advisor_blocks)))
    if not advisor_ids and not drops_unpaired:
        return message, 0
    advice_by_id: Final[Mapping[str, str]] = (
        MappingProxyType(
            {
                result_id: _advisor_result_text(block)
                for block in advisor_blocks
                if (result_id := _advisor_result_id(block)) in advisor_ids
            }
        )
        if replace_with_text
        else MappingProxyType({})
    )
    outputs: Final = MappingProxyType(
        {
            position: _advisor_block_output(block, advisor_ids, advice_by_id, drops_unpaired)
            for position, block in zip(positions, advisor_blocks)
        }
    )
    kept: Final = list(
        chain.from_iterable(
            [outputs[position][0] if position in outputs else (block,) for position, block in enumerate(content)]
        )
    )
    stripped: Final = copy.copy(message)
    if isinstance(stripped, dict):
        stripped["content"] = kept
    return stripped, sum(unpaired for _, unpaired in outputs.values())


_ADVISOR_BLOCK_TYPES: Final = ("server_tool_use", "advisor_tool_result")


def _advisor_block_output(
    block: object, advisor_ids: frozenset[str], advice_by_id: Mapping[str, str], drops_unpaired: bool
) -> tuple[tuple[object, ...], int]:
    paired: Final = _without_advisor_exchange(block, advisor_ids, advice_by_id)
    kept: Final = tuple(filterfalse(_is_advisor_block, paired)) if drops_unpaired else paired
    return kept, len(paired) - len(kept)


def _is_advisor_block(block: object) -> bool:
    match message_field(block, "type"):
        case "server_tool_use":
            return message_field(block, "name") == "advisor"
        case "advisor_tool_result":
            return True
        case _:
            return False


def _advisor_use_id(block: object) -> str | None:
    mapping: Final = as_str_mapping(block)
    if mapping is None or mapping.get("type") != "server_tool_use" or mapping.get("name") != "advisor":
        return None
    use_id: Final = mapping.get("id")
    return use_id if isinstance(use_id, str) else None


def _advisor_result_id(block: object) -> str | None:
    mapping: Final = as_str_mapping(block)
    if mapping is None or mapping.get("type") != "advisor_tool_result":
        return None
    result_id: Final = mapping.get("tool_use_id")
    return result_id if isinstance(result_id, str) else None


def _advisor_result_text(block: object) -> str:
    raw: Final = message_field(block, "content") or ""
    if isinstance(raw, str):
        return raw
    if message_field(raw, "type") == "advisor_result":
        return string_field(raw, "text") or ""
    text_parts: Final = (as_str_mapping(part) for part in parts_of(raw))
    return next((string_field(part, "text") or "" for part in text_parts if part and part.get("type") == "text"), "")


def _without_advisor_exchange(
    block: object, advisor_ids: frozenset[str], advice_by_id: Mapping[str, str]
) -> tuple[object, ...]:
    use_id: Final = _advisor_use_id(block)
    if use_id in advisor_ids:
        advice: Final = advice_by_id.get(use_id, "")
        return ({"type": "text", "text": f"<advisor_feedback>\n{advice}\n</advisor_feedback>"},) if advice else ()
    return () if _advisor_result_id(block) in advisor_ids else (block,)


def _assistant_blocks(message: AllAnthropicPassThroughMessageValues) -> tuple[object, ...]:
    return parts_of(message["content"]) if message["role"] == "assistant" else ()


def _results_with_unloaded_tools(
    messages: Sequence[AllAnthropicPassThroughMessageValues], tool_names: frozenset[str]
) -> tuple[AnthropicToolSearchToolResultBlock, ...]:
    blocks: Final = chain.from_iterable(map(_assistant_blocks, messages))
    results: Final = (result for result in map(anthropic_tool_search_result, blocks) if result is not None)
    return tuple(result for result in results if not tool_names.issuperset(result.tool_names))


def _is_stale_tool_search_block(block: object, stale_ids: frozenset[str]) -> bool:
    match message_field(block, "type"):
        case "server_tool_use":
            return string_field(block, "id") in stale_ids
        case "tool_search_tool_result":
            return string_field(block, "tool_use_id") in stale_ids
        case _:
            return False


def _with_loaded_tool_references_only(block: object, tool_names: frozenset[str]) -> object:
    result: Final = anthropic_tool_search_result(block)
    fields: Final = as_str_mapping(block)
    if result is None or fields is None or tool_names.issuperset(result.tool_names):
        return block
    content: Final = as_str_mapping(fields.get("content")) or MappingProxyType({})
    references: Final = parts_of(content.get("tool_references"))
    loaded: Final = [reference for reference in references if message_field(reference, "tool_name") in tool_names]
    return {**fields, "content": {**content, "tool_references": loaded}}


def _with_loaded_tool_searches_only(
    message: AllAnthropicPassThroughMessageValues, stale_ids: frozenset[str], tool_names: frozenset[str]
) -> AllAnthropicPassThroughMessageValues | None:
    if message["role"] != "assistant":
        return message
    content: Final = message["content"]
    if isinstance(content, str):
        return message
    blocks: Final = list(content)
    kept: Final = [
        _with_loaded_tool_references_only(block, tool_names)
        for block in blocks
        if not _is_stale_tool_search_block(block, stale_ids)
    ]
    if kept == blocks:
        return message
    return {**message, "content": kept} if kept else None


def _tool_reference_renamed(reference: object, name_map: Mapping[str, str]) -> object:
    fields: Final = as_str_mapping(reference)
    name: Final = fields.get("tool_name") if fields is not None else None
    if fields is None or not isinstance(name, str) or name not in name_map:
        return reference
    return {**fields, "tool_name": name_map[name]}


def tool_search_content_renamed(content: object, name_map: Mapping[str, str]) -> object:
    fields: Final = as_str_mapping(content)
    if fields is None or "tool_references" not in fields:
        return content
    references: Final = parts_of(fields["tool_references"])
    return {**fields, "tool_references": [_tool_reference_renamed(reference, name_map) for reference in references]}


def tool_search_result_renamed(block: object, name_map: Mapping[str, str]) -> object:
    fields: Final = as_str_mapping(block)
    if fields is None or fields.get("type") != "tool_search_tool_result":
        return block
    return {**fields, "content": tool_search_content_renamed(fields.get("content"), name_map)}


def replays_tool_search(messages: object) -> bool:
    contents: Final = (message_field(message, "content") for message in parts_of(messages))
    blocks: Final = chain.from_iterable(map(parts_of, contents))
    return any(anthropic_tool_search_result(block) is not None for block in blocks)


def without_stale_tool_search_results(
    messages: Sequence[AllAnthropicPassThroughMessageValues], tools: Sequence[object]
) -> tuple[AllAnthropicPassThroughMessageValues, ...]:
    """
    Leave out the tools a replayed tool search found that are no longer in ``tools``,
    and the whole search, its ``server_tool_use`` and its ``tool_search_tool_result``,
    when none of them are left. Anthropic rejects such a history with "Tool reference
    '<name>' not found in available tools", for example after a follow-up turn removes
    a tool or sends none.
    """
    tool_names: Final = frozenset(name for tool in tools if isinstance(name := message_field(tool, "name"), str))
    unloaded: Final = _results_with_unloaded_tools(messages, tool_names)
    if not unloaded:
        return tuple(messages)
    litellm.verbose_logger.debug(
        "Leaving out the tools a replayed tool search found that this request no longer sends: %s",
        sorted(frozenset(chain.from_iterable(result.tool_names for result in unloaded)) - tool_names),
    )
    stale_ids: Final = frozenset(result.tool_use_id for result in unloaded if tool_names.isdisjoint(result.tool_names))
    return tuple(
        kept
        for message in messages
        if (kept := _with_loaded_tool_searches_only(message, stale_ids, tool_names)) is not None
    )


_INVALID_THINKING_SIGNATURE_MARKERS: Final = ("invalid", "valid string", "field required")


def is_anthropic_invalid_thinking_signature_error(error_text: str) -> bool:
    if not error_text:
        return False
    lower: Final = error_text.lower()
    return (
        "thinking" in lower
        and "signature" in lower
        and any(marker in lower for marker in _INVALID_THINKING_SIGNATURE_MARKERS)
    )


def is_anthropic_invalid_thinking_block_error(error_text: str) -> bool:
    """
    Detect Anthropic 400 errors caused by invalid thinking blocks in replayed
    history: a missing or invalid signature, or a block with empty thinking text.

    Known error formats:
    {"message":"messages.2.content.0.thinking.signature.str: Input should be a valid string"}
    messages.N.content.M.thinking.signature.str: Input should be a valid string
    messages.N.content.M: Invalid `signature` in `thinking` block
    messages.N.content.M.thinking: each thinking block must contain thinking
    messages.N.content.M.thinking.signature: Field required
    messages.N.content.M: Invalid `data` in `redacted_thinking` block
    """
    if not error_text:
        return False
    if is_anthropic_invalid_thinking_signature_error(error_text):
        return True
    lower: Final = error_text.lower()
    return "thinking" in lower and (
        "must contain thinking" in lower or "invalid `data` in `redacted_thinking`" in lower
    )


def is_anthropic_missing_leading_thinking_error(error_text: str) -> bool:
    return "must start with a thinking block" in error_text


def _is_tool_result(block: object) -> bool:
    match block:
        case {"type": "tool_result"}:
            return True
        case _:
            return False


def _continues_the_final_turn(message: object) -> bool:
    fields: Final = as_str_mapping(message)
    if fields is None or fields.get("role") != "user":
        return True
    return any(map(_is_tool_result, as_object_list(fields.get("content")) or ()))


def _is_assistant(message: object) -> bool:
    fields: Final = as_str_mapping(message)
    return fields is not None and fields.get("role") == "assistant"


def _is_unsigned_thinking_block(block: object) -> bool:
    match block:
        case {"type": "thinking", "signature": str() as signature} if signature:
            return False
        case {"type": "thinking"}:
            return True
        case _:
            return False


def _is_claude_thinking_opener(block: object) -> bool:
    return _is_thinking_block(block) and not is_encrypted_reasoning_block(block)


def _opens_with(message: object, opens: Callable[[object], bool]) -> bool:
    fields: Final = as_str_mapping(message)
    content: Final = as_object_list(fields.get("content")) if fields is not None else None
    return opens(next(iter(content or ()), None))


def _final_turn_opens_with(messages: Sequence[object], opens: Callable[[object], bool]) -> bool:
    final_turn: Final = tuple(takewhile(_continues_the_final_turn, reversed(messages)))
    return _opens_with(next(filter(_is_assistant, reversed(final_turn)), None), opens)


def final_turn_opens_with_thinking(messages: object) -> bool:
    return _final_turn_opens_with(as_object_list(messages) or (), _is_claude_thinking_opener)


def lost_the_thinking_that_opened_the_final_turn(
    caller_messages: Sequence[object], sent_messages: object, *, after_a_thinking_strip: bool
) -> bool:
    removed_by_litellm: Final = _final_turn_opens_with(caller_messages, _is_unsigned_thinking_block) or (
        after_a_thinking_strip and _final_turn_opens_with(caller_messages, _is_thinking_block)
    )
    return removed_by_litellm and not final_turn_opens_with_thinking(sent_messages)


_ANTHROPIC_TOOL_USE_ID_PATTERN_ERROR: Final = re.compile(
    r"(?:tool_use\.id|tool_result\.tool_use_id): String should match pattern"
)


def is_anthropic_tool_use_id_pattern_error(error_text: str) -> bool:
    """messages.N.content.M.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'"""
    return _ANTHROPIC_TOOL_USE_ID_PATTERN_ERROR.search(error_text) is not None


def messages_with_renamed_tool_use_ids(messages: object) -> Sequence[object] | None:
    listed: Final = as_object_list(messages)
    if listed is None:
        return None
    renamed: Final = sanitize_tool_use_ids_in_anthropic_messages(listed)
    return None if renamed == listed else renamed


def _object_without_unsignable_thinking(message: object) -> object | None:
    fields: Final = as_str_mapping(message)
    return message if fields is None else _without_unsignable_thinking(dict(fields))


def messages_without_unsignable_thinking(messages: object) -> Sequence[object] | None:
    listed: Final = as_object_list(messages)
    if listed is None:
        return None
    kept: Final = tuple(message for message in map(_object_without_unsignable_thinking, listed) if message is not None)
    return None if kept == tuple(listed) else kept


_ADAPTIVE_THINKING_KEYS: Final = (
    AnthropicThinkingParam.__required_keys__ | AnthropicThinkingParam.__optional_keys__
) - {"budget_tokens"}


def carried_thinking_keys(
    thinking: Mapping[object, object], rebuilt_keys: frozenset[str], drop_params: bool
) -> Mapping[object, object]:
    drops_unknown_keys: Final = drop_params or litellm.drop_params is True
    return {
        key: value
        for key, value in thinking.items()
        if key not in rebuilt_keys and (key in _ADAPTIVE_THINKING_KEYS or not drops_unknown_keys)
    }


def adaptive_thinking_from_legacy(
    thinking: Mapping[object, object], custom_llm_provider: str, drop_params: bool
) -> Mapping[object, object]:
    display: Final = thinking.get("display")
    keeps_display: Final = display in ("summarized", "omitted") or (
        display == "updates" and custom_llm_provider in LEGACY_THINKING_DISPLAY_UPDATES_PROVIDERS
    )
    return {
        **carried_thinking_keys(
            thinking, rebuilt_keys=frozenset(("type", "budget_tokens", "display")), drop_params=drop_params
        ),
        "type": "adaptive",
        **({"display": display} if keeps_display else {}),
    }


def _effort_for_budget(budget_tokens: int, *, takes_xhigh: bool) -> str:
    if takes_xhigh and budget_tokens >= DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET:
        return "xhigh"
    if budget_tokens >= DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET:
        return "high"
    if budget_tokens >= DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET:
        return "medium"
    return "low"


def is_anthropic_thinking_binding_mismatch_error(error_text: str) -> bool:
    """messages.N.content.M: Invalid `signature` in `thinking` block. The block is bound to a different conversation."""
    return "bound to a different conversation" in error_text.lower()


def is_anthropic_thinking_strip_error(error_text: str) -> bool:
    """A binding mismatch goes back to the caller, since a strip mints thinking against a history it never sends."""
    return is_anthropic_invalid_thinking_block_error(error_text) and not is_anthropic_thinking_binding_mismatch_error(
        error_text
    )


def anthropic_request_errors_on_thinking_binding_mismatch(request_body: object) -> bool:
    """``thinking.block_binding.prefix_mismatch_behavior: error`` is the caller asking
    for the 400, so a retry that strips thinking must not override it."""
    body: Final = validated_object_mapping(request_body)
    thinking: Final = validated_object_mapping(body.get("thinking")) if body is not None else None
    binding: Final = validated_object_mapping(thinking.get("block_binding")) if thinking is not None else None
    return binding is not None and binding.get("prefix_mismatch_behavior") == "error"


def stripped_thinking_after(earlier_error_texts: Iterable[str]) -> bool:
    return any(is_anthropic_thinking_strip_error(earlier) for earlier in earlier_error_texts)


def counted_thinking_retries(error_texts: Sequence[str]) -> int:
    """
    The first retry that removes thinking stays out of the retry budget, since every later thinking error removes
    every thinking block, so thinking recovery never takes more of the budget than the one retry it used to.
    """
    removed_thinking: Final = any(
        is_anthropic_thinking_strip_error(text) or is_anthropic_missing_leading_thinking_error(text)
        for text in error_texts
    )
    return len(error_texts) - 1 if removed_thinking else len(error_texts)


def is_binding_mismatch_after_a_thinking_strip(error_text: str, earlier_error_texts: Iterable[str]) -> bool:
    """
    A binding mismatch that follows LiteLLM's own removal of a rejected block, such as a history whose system prompt
    changed, so the later blocks LiteLLM kept were never valid for this request.
    """
    return is_anthropic_thinking_binding_mismatch_error(error_text) and stripped_thinking_after(earlier_error_texts)


_CLAUDE_STRICT_TOOLS_REJECTION: Final = re.compile(
    r"Too many strict tools \(\d+\)"
    r"|Schemas contains too many (?:optional parameters|parameters with union types)"
    r"|[Cc]ompiled grammar (?:is too large|size)"
    r"|tools\.\d+\.custom(?:\.strict)?: "
    r"|Grammar compilation timed out"
)
_CLAUDE_TOOLS_ADAPTER: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def is_claude_strict_tools_rejection(status_code: int, error_text: str) -> bool:
    return status_code == 400 and _CLAUDE_STRICT_TOOLS_REJECTION.search(error_text) is not None


@dataclass(frozen=True, slots=True)
class ToolsWithoutStrict:
    tools: tuple[Mapping[str, object], ...]
    dropped_count: int


def tools_without_strict(tools: object) -> ToolsWithoutStrict | None:
    try:
        validated: Final = _CLAUDE_TOOLS_ADAPTER.validate_python(tools)
    except ValidationError:
        return None
    dropped_count: Final = sum(tool.get("strict") is True for tool in validated)
    if dropped_count == 0:
        return None
    return ToolsWithoutStrict(
        tools=tuple({key: value for key, value in tool.items() if key != "strict"} for tool in validated),
        dropped_count=dropped_count,
    )


def warn_claude_strict_tools_dropped(dropped_count: int) -> None:
    litellm.verbose_logger.warning(
        "Claude rejected the request's strict schemas, so litellm removed `strict` from every tool (%d had "
        "strict true) and sent the request again because drop_params is set.",
        dropped_count,
    )


def strip_thinking_blocks_from_anthropic_messages(messages: Sequence[object]) -> list[object]:
    """
    Return a new message list with thinking / redacted_thinking content blocks removed
    from each message. Used to recover from invalid thinking signatures on retry.

    Messages whose content is a list and becomes empty after stripping are omitted,
    since Anthropic rejects empty content arrays.
    """
    out: Final[list[object]] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        mm = copy.deepcopy(m)
        content = mm.get("content")
        if isinstance(content, list):
            filtered = [
                b for b in content if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))
            ]
            if not filtered:
                continue
            mm["content"] = filtered
        out.append(mm)
    return out


def _replayable_message(message: dict[str, object]) -> dict | None:  # mutable-ok: Anthropic message payload shape
    if not isinstance(message, Mapping):
        return message
    content: Final = message.get("content")
    if not isinstance(content, list):
        return message
    kept: Final = [_with_native_redacted_data(b) for b in content if not is_encrypted_reasoning_block(b)]
    if kept == content:
        return message
    if not kept:
        return None
    return {**message, "content": kept}


_CONTENT_BLOCK: Final = TypeAdapter(dict[str, object])


def _with_native_redacted_data(block: object) -> object:
    if not isinstance(block, Mapping):
        return block
    match _CONTENT_BLOCK.validate_python(block):
        case {"type": "redacted_thinking", "data": str() as data} as redacted:
            return {**redacted, "data": native_redacted_thinking_data(data)}
        case _:
            return block


def strip_encrypted_reasoning_blocks_from_anthropic_messages(
    messages: Sequence[dict[str, object]],  # mutable-ok: Anthropic message payload shape
) -> list[dict[str, object]]:  # mutable-ok: AnthropicMessagesRequest.messages is typed list[dict]
    """
    Drop thinking / redacted_thinking blocks that carry another provider's encrypted
    reasoning (a turn the Responses API bridge served) before the request reaches
    Anthropic, which cannot verify them. Anthropic's own signed blocks are kept, with a
    redacted block's Bedrock Converse-wrapped `data` unwrapped back to Claude's own.
    """
    stripped: Final = (_replayable_message(m) for m in messages)
    return [m for m in stripped if m is not None]


def _is_clear_thinking_edit(edit: object) -> bool:
    match edit:
        case {"type": str(edit_type)}:
            return edit_type.startswith("clear_thinking_")
        case _:
            return False


def requests_thinking(thinking: object) -> bool:
    match thinking:
        case {"type": "enabled" | "adaptive"}:
            return True
        case _:
            return False


def disables_thinking(thinking: object) -> bool:
    match thinking:
        case {"type": "disabled"}:
            return True
        case _:
            return False


def drop_clear_thinking_edits(params: MutableMapping[str, object]) -> bool:  # mutable-ok: edits in place
    raw_context_management: Final = params.get("context_management")
    if not isinstance(raw_context_management, dict):
        return False
    context_management: Final = OBJECT_MAPPING_ADAPTER.validate_python(raw_context_management)
    raw_edits: Final = context_management.get("edits")
    if not isinstance(raw_edits, list):
        return False
    edits: Final = OBJECT_LIST_ADAPTER.validate_python(raw_edits)
    kept_edits: Final = [edit for edit in edits if not _is_clear_thinking_edit(edit)]
    if len(kept_edits) == len(edits):
        return False
    if not kept_edits and len(context_management) == 1:
        params.pop("context_management")
        return True
    params["context_management"] = {  # rebind-ok: callers mutate their request params in place
        **context_management,
        "edits": kept_edits,
    }
    return True


def drop_clear_thinking_edits_for_model(
    params: MutableMapping[str, object],  # mutable-ok: edits in place
    model: str,
    custom_llm_provider: str,
    *,
    warn: bool = True,
    effort_decided: bool = False,
) -> None:
    if (
        not has_clear_thinking_edit(params)
        or _thinking_keeps_clear_thinking_edits(params, model, custom_llm_provider)
        or not drop_clear_thinking_edits(params)
    ):
        return
    if not warn:
        return
    model_default_decided: Final = not effort_decided and "thinking" not in params and "reasoning_effort" not in params
    litellm.verbose_logger.warning(
        "litellm removed the clear_thinking context-management edit for model %s because the request goes out with "
        "thinking off.%s",
        model,
        " If this model thinks by default, set model_info.thinking_on_by_default to true to keep the edit."
        if model_default_decided
        else "",
    )


def _thinking_keeps_clear_thinking_edits(params: Mapping[str, object], model: str, custom_llm_provider: str) -> bool:
    match params.get("thinking"):
        case {"type": "between_tools"}:
            return False
        case _:
            return AnthropicModelInfo.will_think(model, custom_llm_provider, params)


def drop_clear_thinking_edits_for_dropped_thinking(
    params: MutableMapping[str, object],  # mutable-ok: edits in place
    model: str,
    custom_llm_provider: str,
) -> None:
    if not has_clear_thinking_edit(params) or _effort_decides_thinking(params, model, custom_llm_provider):
        return
    drop_clear_thinking_edits_for_model(params, model, custom_llm_provider)


def effort_none_pin_drops_clear_thinking_edits(
    model: str, custom_llm_provider: str, request_params: Mapping[str, object], max_tokens: object
) -> bool:
    if not has_clear_thinking_edit(request_params):
        return False
    provider: Final = next((member for member in LlmProviders if member.value == custom_llm_provider), None)
    if provider is None:
        return False
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
    from litellm.utils import ProviderConfigManager

    config: Final = ProviderConfigManager.get_provider_anthropic_messages_config(model=model, provider=provider)
    return isinstance(
        config, AnthropicMessagesConfig
    ) and not AnthropicMessagesConfig().keeps_clear_thinking_edits_under_effort_none(
        request_params["context_management"],
        model,
        custom_llm_provider,
        max_tokens if isinstance(max_tokens, int) else None,
    )


def _effort_decides_thinking(params: Mapping[str, object], model: str, custom_llm_provider: str) -> bool:
    output_config: Final = as_str_mapping(params.get("output_config"))
    if output_config is None or output_config.get("effort") is None:
        return False
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    return not AnthropicConfig.is_adaptive_thinking_model(
        model, custom_llm_provider
    ) and not AnthropicConfig.model_supports_effort_param(model, custom_llm_provider)


def has_clear_thinking_edit(params: Mapping[str, object] | Mapping[object, object]) -> bool:
    raw_context_management: Final = params.get("context_management")
    if not isinstance(raw_context_management, dict):
        return False
    raw_edits: Final = OBJECT_MAPPING_ADAPTER.validate_python(raw_context_management).get("edits")
    if not isinstance(raw_edits, list):
        return False
    return any(_is_clear_thinking_edit(edit) for edit in OBJECT_LIST_ADAPTER.validate_python(raw_edits))


def _without_unsignable_thinking(
    message: dict[str, object],  # mutable-ok: AnthropicMessagesRequest.messages is typed list[dict]
) -> dict[str, object] | None:  # mutable-ok: AnthropicMessagesRequest.messages is typed list[dict]
    fields: Final = as_str_mapping(message)
    content: Final = as_object_list(fields.get("content")) if fields is not None else None
    if content is None:
        return message
    kept: Final = [block for block in content if not is_unsignable_thinking_block(block)]
    if len(kept) == len(content):
        return message
    return {**message, "content": kept} if kept else None


def strip_unsignable_thinking_blocks_for_claude(
    messages: list[dict[str, object]],  # mutable-ok: AnthropicMessagesRequest.messages is typed list[dict]
    model: str,
    base_model: str | None = None,
    *,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
) -> list[dict[str, object]]:  # mutable-ok: AnthropicMessagesRequest.messages is typed list[dict]
    """
    Drop thinking blocks Claude cannot verify (no signature, or another provider's
    encrypted reasoning) before /v1/messages sends the request to a Claude model on
    the native or chat adapter route, since Claude answers 400 to them, a pending
    tool turn included. Other targets (DeepSeek, MiniMax, GLM), and a Claude name
    served by one of their Anthropic-compatible hosts, need their unsigned reasoning replayed.
    """
    if not any(
        verifies_claude_thinking_signatures(custom_llm_provider, name, api_base) for name in (model, base_model or "")
    ):
        return messages
    return [m for m in map(_without_unsignable_thinking, messages) if m is not None]


def _json_message_without_unsignable_thinking(message: Mapping[str, JsonValue]) -> Mapping[str, JsonValue] | None:
    content: Final = message.get("content")
    if not isinstance(content, list):
        return message
    kept: Final = [block for block in content if not is_unsignable_thinking_block(block)]
    if len(kept) == len(content):
        return message
    return {**message, "content": kept} if kept else None


def strip_unsigned_thinking_from_anthropic_messages(
    messages: Sequence[Mapping[str, JsonValue]],
) -> list[Mapping[str, JsonValue]]:  # mutable-ok: the count_tokens body sends messages as a JSON list
    stripped: Final = (_json_message_without_unsignable_thinking(message) for message in messages)
    return [message for message in stripped if message is not None]


def _json_block_without_provider_specific_fields(block: JsonValue) -> JsonValue:
    if not isinstance(block, dict) or "provider_specific_fields" not in block:
        return block
    return {key: value for key, value in block.items() if key != "provider_specific_fields"}


def json_message_without_provider_specific_fields(message: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    content: Final = message.get("content")
    if not isinstance(content, list):
        return message
    return {**message, "content": [_json_block_without_provider_specific_fields(block) for block in content]}


def anthropic_message_objects(messages: Sequence[JsonValue]) -> Sequence[Mapping[str, JsonValue]] | None:
    objects: Final = tuple(message for message in messages if isinstance(message, dict))
    return objects if len(objects) == len(messages) else None


def strip_thinking_blocks_from_anthropic_messages_request_dict(
    data: dict[str, object],
) -> None:
    """
    Mutate an Anthropic Messages-style request dict: strip thinking blocks from
    ``messages`` and remove ``thinking`` unless a ``clear_thinking_*`` edit needs it.
    """
    msgs: Final = data.get("messages")
    if isinstance(msgs, list):
        data["messages"] = strip_thinking_blocks_from_anthropic_messages(msgs)
    if not has_clear_thinking_edit(data):
        data.pop("thinking", None)


def anthropic_messages_request_without_thinking(request: Mapping[str, object]) -> Mapping[str, object]:
    messages: Final = as_object_list(request.get("messages"))
    keeps_thinking: Final = has_clear_thinking_edit(request)
    return MappingProxyType(
        {
            **{key: value for key, value in request.items() if key != "thinking" or keeps_thinking},
            **({} if messages is None else {"messages": strip_thinking_blocks_from_anthropic_messages(messages)}),
        }
    )


_ADAPTIVE_THINKING: Final[Mapping[str, object]] = MappingProxyType({"type": "adaptive"})


def _thinking_the_call_sends(
    request: Mapping[str, object], model: str, custom_llm_provider: str
) -> Mapping[str, object] | None:
    """A request that sets no thinking sends what its ``reasoning_effort`` maps to, and a model that thinks by default
    reads a missing setting, or a ``disabled`` one it cannot honor, as adaptive."""
    requested: Final = request.get("thinking")
    thinking: Final = as_str_mapping(requested)
    if requested is not None and not AnthropicModelInfo.ignores_disabled_thinking(thinking, model, custom_llm_provider):
        return thinking
    reasoning_effort: Final = request.get("reasoning_effort")
    if requested is None and isinstance(reasoning_effort, str):
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        return (
            None
            if reasoning_effort == "none"
            else AnthropicConfig.map_reasoning_effort(reasoning_effort, model, custom_llm_provider)
        )
    return _ADAPTIVE_THINKING if AnthropicModelInfo.thinks_by_default(model, custom_llm_provider) else None


def _sent_on_native_messages(model: str, custom_llm_provider: str, api_base: str | None) -> bool:
    from litellm.llms.anthropic.messages.native.utils import provider_messages_config

    config: Final = provider_messages_config(model, custom_llm_provider or inferred_provider(model), api_base)
    return config is not None and config.is_native_messages_route() and config.takes_thinking_block_binding()


def anthropic_request_dropping_mismatched_thinking(
    request: Mapping[str, object], model: str, custom_llm_provider: str, api_base: str | None
) -> Mapping[str, object]:
    """The provider drops only the thinking blocks bound to another prefix, keeping a binding the caller set. Only
    Claude's adaptive thinking models check the prefix, and only a native Messages route to a provider that serves
    Claude sends the setting as written, since a chat adapter rejects or rewrites ``thinking``."""
    if not AnthropicModelInfo.is_adaptive_thinking_model(model, custom_llm_provider) or not _sent_on_native_messages(
        model, custom_llm_provider, api_base
    ):
        return request
    thinking: Final = _thinking_the_call_sends(request, model, custom_llm_provider)
    if thinking is None or thinking.get("type") not in ("adaptive", "enabled") or "block_binding" in thinking:
        return request
    return MappingProxyType(
        {**request, "thinking": {**thinking, "block_binding": {"prefix_mismatch_behavior": "drop_block"}}}
    )


def _litellm_params_of(deployment: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = deployment.get("litellm_params")
    return _REQUEST_MAPPING.validate_python(params) if isinstance(params, dict) else MappingProxyType({})


def _as_routed_to(request: Mapping[str, object], deployment: Mapping[str, object]) -> Mapping[str, object]:
    """The router fills a thinking setting the request leaves out from the deployment's own."""
    params: Final = _litellm_params_of(deployment)
    if "thinking" in request or "thinking" not in params:
        return request
    return MappingProxyType({**request, "thinking": params["thinking"]})


def _requested_route(request: Mapping[str, object]) -> tuple[str, str, str | None]:
    model: Final = request.get("model")
    custom_llm_provider: Final = request.get("custom_llm_provider")
    api_base: Final = request.get("api_base")
    return (
        model if isinstance(model, str) else "",
        custom_llm_provider if isinstance(custom_llm_provider, str) else "",
        api_base if isinstance(api_base, str) else None,
    )


async def send_dropping_mismatched_thinking(
    send: Callable[[Mapping[str, object]], Awaitable[_SentT]],
    request: Mapping[str, object],
    *,
    caller_request: Mapping[str, object],
    deployments: Sequence[Mapping[str, object]] | None = None,
) -> _SentT:
    """For a request LiteLLM built, whose thinking the provider binds to a prefix the caller never sent. One
    with no thinking setting to carry the binding is resent once without thinking. A request the proxy router
    sends to one of ``deployments`` gets the drop at send time on the deployment the router picks, a fallback
    included, with that deployment's own thinking setting, and no resend when any of them asks for the binding
    error."""
    pinned: Final = anthropic_request_errors_on_thinking_binding_mismatch(caller_request) or any(
        anthropic_request_errors_on_thinking_binding_mismatch(_as_routed_to(request, deployment))
        for deployment in deployments or ()
    )
    routed: Final = deployments is not None
    bound: Final = (
        request
        if pinned or routed
        else anthropic_request_dropping_mismatched_thinking(request, *_requested_route(request))
    )
    with litellm_built_history() if routed and not pinned else nullcontext():
        try:
            return await send(bound)
        except litellm.BadRequestError as error:
            unbound: Final = anthropic_messages_request_without_thinking(bound)
            if not is_anthropic_thinking_binding_mismatch_error(str(error)) or pinned or unbound == bound:
                raise
            _record_thinking_strip(caller_request.get("litellm_logging_obj"), error)
            return await send(unbound)


def _record_thinking_strip(logging_obj: object, error: Exception) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.recovered_provider_errors import build_recovered_provider_error_from_exception

    if not isinstance(logging_obj, Logging):
        return
    existing: Final = tuple(logging_obj.recovered_provider_errors or ())
    logging_obj.record_recovered_provider_errors(
        (
            *existing,
            build_recovered_provider_error_from_exception(
                error=error, attempt=len(existing) + 1, trigger="thinking_strip"
            ),
        )
    )


_THINKING_BLOCK_LOCATION: Final = re.compile(r"messages\.(\d+)\.content\.(\d+)")


def _named_thinking_block_locations(error_text: str) -> frozenset[tuple[int, int]]:
    return frozenset(
        (int(message_index), int(block_index))
        for message_index, block_index in (match.groups("") for match in _THINKING_BLOCK_LOCATION.finditer(error_text))
    )


def _is_thinking_block(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    return fields is not None and fields.get("type") in ("thinking", "redacted_thinking")


def _holds_thinking_block(messages: Sequence[object], location: tuple[int, int]) -> bool:
    message_index, block_index = location
    fields: Final = as_str_mapping(messages[message_index]) if message_index < len(messages) else None
    content: Final = as_object_list(fields.get("content")) if fields is not None else None
    return content is not None and block_index < len(content) and _is_thinking_block(content[block_index])


def _message_without_thinking_blocks_through(message_index: int, message: object, cutoff: tuple[int, int]) -> object:
    fields: Final = as_str_mapping(message)
    content: Final = as_object_list(fields.get("content")) if fields is not None else None
    if fields is None or content is None or message_index > cutoff[0]:
        return message
    kept: Final = tuple(
        block
        for block_index, block in enumerate(content)
        if (message_index, block_index) > cutoff or not _is_thinking_block(block)
    )
    if len(kept) == len(content):
        return message
    return {**fields, "content": list(kept)} if kept else _DROP_ANTHROPIC_MESSAGE


def _messages_without_thinking_through_named_block(
    messages: Sequence[object], error_text: str
) -> Sequence[object] | None:
    cutoff: Final = max(
        (
            location
            for location in _named_thinking_block_locations(error_text)
            if _holds_thinking_block(messages, location)
        ),
        default=None,
    )
    if cutoff is None:
        return None
    return tuple(
        kept
        for kept in (
            _message_without_thinking_blocks_through(message_index, message, cutoff)
            for message_index, message in enumerate(messages)
        )
        if kept is not _DROP_ANTHROPIC_MESSAGE
    )


def messages_without_invalid_thinking_blocks(
    messages: object, error_text: str, *, every_block: bool = False
) -> Sequence[object] | None:
    """
    Remove the thinking block the error names and every thinking block before it, since Anthropic only accepts an
    unbroken run of a conversation's thinking blocks. An error naming no block, or ``every_block``, removes every
    thinking block, and one naming a block the request does not hold gives None so the provider error stands.
    """
    listed: Final = as_object_list(messages)
    if listed is None:
        return None
    named: Final = None if every_block else _messages_without_thinking_through_named_block(listed, error_text)
    if named is not None:
        return named
    if every_block or not _THINKING_BLOCK_LOCATION.search(error_text):
        return tuple(strip_thinking_blocks_from_anthropic_messages(listed))
    return None


def strips_invalid_thinking_block_from_anthropic_messages_request(
    request_body: Mapping[object, object], error_text: str, *, every_block: bool = False
) -> bool:
    messages: Final = as_object_list(request_body.get("messages"))
    if messages is None:
        return False
    stripped: Final = messages_without_invalid_thinking_blocks(messages, error_text, every_block=every_block)
    return stripped is not None and stripped != tuple(messages)


_DROP_ANTHROPIC_MESSAGE: Final = object()


def _strip_empty_content_blocks_from_message(message: object) -> object:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return message
    content: Final = message["content"]
    from_user: Final = message.get("role") in ("user",)
    filtered: Final = [
        block
        for block in content
        if not _is_empty_text_block(block, from_user) and not is_empty_unsigned_thinking_block(block)
    ]
    if len(filtered) == len(content):
        return message
    return {**message, "content": filtered} if filtered else _DROP_ANTHROPIC_MESSAGE


def strip_empty_content_blocks_from_anthropic_messages(
    messages: Sequence[object],
) -> Sequence[object]:
    """
    Return a new message list with empty or whitespace-only ``{"type": "text"}``
    content blocks and empty *unsigned* ``{"type": "thinking"}`` blocks removed.

    Anthropic's API rejects requests containing such blocks with
    ``"messages: text content blocks must be non-empty"`` and
    ``"messages.N.content.M.thinking: each thinking block must contain
    thinking"`` respectively.  Assistant messages routinely arrive with
    ``{"type": "text", "text": ""}`` alongside ``tool_use`` blocks (see
    anthropics/anthropic-sdk-python#461), and a turn served by a
    non-Anthropic reasoning model through the /v1/messages bridge can carry
    ``{"type": "thinking", "thinking": ""}`` when the model produced no
    reasoning text (e.g. it went straight to parallel tool calls).
    Multi-turn tool-use clients (e.g. Claude Code) loop these prior responses
    back as conversation history, which then causes the next request to 400
    on the unified ``/v1/messages`` path.  ``/v1/chat/completions`` already
    handles this in ``anthropic_messages_pt``; this helper provides the
    equivalent guarantee for the native Anthropic Messages path.

    A thinking block with empty text but a non-empty ``signature`` is kept:
    it is the default response shape of Claude Opus 4.8 / Fable 5 / Fable 5.1
    (``thinking.display`` omitted), the signature is the model's preserved
    reasoning, and Anthropic accepts it on input.  ``redacted_thinking``
    blocks are never touched: they carry opaque ``data`` instead of thinking
    text.

    Messages whose content is a list and becomes empty after stripping are
    omitted, matching :func:`strip_thinking_blocks_from_anthropic_messages`.
    The caller's list and its content blocks are never mutated; modified
    messages are returned as shallow copies with a fresh content list.
    """
    return [
        stripped_message
        for message in messages
        if (stripped_message := _strip_empty_content_blocks_from_message(message)) is not _DROP_ANTHROPIC_MESSAGE
    ]


def _is_empty_text_block(block: object, from_user: bool) -> bool:
    match block:
        case {"type": "text", "text": str() as text}:
            return not text.strip()
        case {"type": "text", "text": object()}:
            return not from_user
        case {"type": "text"}:
            return True
        case _:
            return False


def is_empty_thinking_block(block: object) -> bool:
    """
    True for a ``{"type": "thinking"}`` content block whose thinking text is
    missing, not a string, or empty/whitespace-only after ``.strip()``,
    whatever its signature.  This is a shape check only; whether such a block
    may be sent to Anthropic depends on the signature, see
    :func:`is_empty_unsigned_thinking_block`.  ``redacted_thinking`` blocks are
    a different type and always return False.
    """
    if not isinstance(block, dict) or block.get("type") != "thinking":
        return False
    thinking: Final = block.get("thinking")
    return not isinstance(thinking, str) or not thinking.strip()


def is_empty_unsigned_thinking_block(block: object) -> bool:
    """
    True for an empty ``{"type": "thinking"}`` block carrying no signature.

    Used on both the emit and the request side: a thinking block is dropped
    only when it holds nothing the provider or the client could use.  A
    signature-only block is a real provider response (Claude Opus 4.8 /
    Fable 5 / Fable 5.1 return it by default, and Bedrock Converse under
    adaptive thinking emits a reasoning block with empty text and only a
    signature); the client needs the signature to replay reasoning across
    tool-use turns, and Anthropic accepts the replayed block and binds it to
    its prefix.  Only an empty block with no signature (a turn a
    non-Anthropic reasoning model served through the bridge) is rejected
    with ``"each thinking block must contain thinking"`` and must go.
    """
    if not isinstance(block, dict) or not is_empty_thinking_block(block):
        return False
    return not block.get("signature")


def normalize_anthropic_tool_use_id(raw_id: str) -> str:
    """
    Normalize a tool_use / tool_result id for Anthropic's ``^[a-zA-Z0-9_-]+$``
    pattern.

    Strips Gemini thought-signature suffixes (``__thought__``) first, then
    replaces any remaining invalid characters with underscores.
    """
    base_id = raw_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0] if THOUGHT_SIGNATURE_SEPARATOR in raw_id else raw_id
    sanitized: Final = re.sub(r"[^a-zA-Z0-9_-]", "_", base_id)
    return fill_empty_tool_use_id(sanitized)


def fill_empty_tool_use_id(raw_id: str) -> str:
    return raw_id or "tool_use_id"


def _sanitize_tool_use_id_content_block(block: object, rename: Callable[[str], str]) -> object:
    if not isinstance(block, dict):
        return block
    block_type: Final = block.get("type")
    if block_type in ("tool_use", "server_tool_use"):
        raw_id = block.get("id")
        if isinstance(raw_id, str):
            normalized = rename(raw_id)
            if normalized != raw_id:
                return {**block, "id": normalized}
    elif block_type == "tool_result":
        raw_id = block.get("tool_use_id")
        if isinstance(raw_id, str):
            normalized = rename(raw_id)
            if normalized != raw_id:
                return {**block, "tool_use_id": normalized}
    return block


def sanitize_tool_use_ids_in_anthropic_messages(
    messages: Sequence[object], rename: Callable[[str], str] = normalize_anthropic_tool_use_id
) -> Sequence[object]:
    """
    Return a new message list with ``tool_use`` / ``server_tool_use`` ``id`` and
    ``tool_result`` ``tool_use_id`` values rewritten to satisfy Anthropic's
    ``^[a-zA-Z0-9_-]+$`` requirement.

    Cross-provider clients (e.g. Claude Code routed through kimi) may replay
    conversation history containing ids like ``functions.Bash:0`` with ``.``
    and ``:`` — valid on the upstream provider but rejected by Anthropic when
    the session is switched to a native Anthropic deployment.
    """
    return [_sanitize_tool_use_ids_in_message(message, rename) for message in messages]


def _sanitize_tool_use_ids_in_message(message: object, rename: Callable[[str], str]) -> object:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return message
    content: Final = message["content"]
    new_content: Final = [_sanitize_tool_use_id_content_block(block, rename) for block in content]
    return message if new_content == content else {**message, "content": new_content}


class _ReplayedSearchQuery(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    query: str = ""


class _ReplayedWebSearchResult(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["web_search_result"]
    url: str = ""
    title: str = ""
    snippet: str = ""
    encrypted_content: str = ""


class _ReplayedWebSearchToolResultError(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["web_search_tool_result_error"]
    error_code: str = ""


class _ReplayedWebSearchToolResult(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["web_search_tool_result"]
    tool_use_id: str
    content: tuple[_ReplayedWebSearchResult, ...] | _ReplayedWebSearchToolResultError


class _ReplayedServerToolUse(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["server_tool_use"]
    id: str
    input: _ReplayedSearchQuery = _ReplayedSearchQuery()


class _TextBlock(LiteLLMBaseModel):
    type: Literal["text"] = "text"
    text: str


_WEB_SEARCH_TOOL_RESULT_ADAPTER: Final = TypeAdapter(_ReplayedWebSearchToolResult)
_SERVER_TOOL_USE_ADAPTER: Final = TypeAdapter(_ReplayedServerToolUse)


def _flattenable_web_search_tool_result(block: object) -> _ReplayedWebSearchToolResult | None:
    """
    The parsed block when it is a ``web_search_tool_result`` carrying no
    ``encrypted_content``, else None for anything Anthropic itself issued.
    """
    try:
        parsed: Final = _WEB_SEARCH_TOOL_RESULT_ADAPTER.validate_python(block)
    except ValidationError:
        return None
    if isinstance(parsed.content, tuple) and any(result.encrypted_content for result in parsed.content):
        return None
    return parsed


def _replayed_server_tool_use(block: object) -> _ReplayedServerToolUse | None:
    try:
        return _SERVER_TOOL_USE_ADAPTER.validate_python(block)
    except ValidationError:
        return None


def anthropic_server_tool_call_params(message: object) -> tuple[ChatCompletionAssistantToolCall, ...]:
    fields: Final = validated_object_mapping(message_field(message, "provider_specific_fields"))
    try:
        return _SERVER_TOOL_CALLS_ADAPTER.validate_python(fields.get("server_tool_calls", ()) if fields else ())
    except ValidationError:
        return ()


def anthropic_server_tool_calls(message: object) -> tuple[ChatCompletionMessageToolCall, ...]:
    return tuple(_message_tool_call_from_params(call) for call in anthropic_server_tool_call_params(message))


def tool_calls_with_server_tool_calls(
    message: object,
) -> tuple[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall, ...]:
    client_tool_calls: Final = tuple(
        call
        for tool_call in parts_of(message_field(message, "tool_calls"))
        if (call := _client_message_tool_call(tool_call)) is not None
    )
    return (*anthropic_server_tool_calls(message), *client_tool_calls)


def carries_anthropic_server_state(holder: object) -> bool:
    fields: Final = validated_object_mapping(message_field(holder, "provider_specific_fields")) or {}
    return any(fields.get(key) for key in _SERVER_STATE_FIELD_KEYS)


def anthropic_server_call_fields(holder: object) -> Mapping[str, object]:
    fields: Final = validated_object_mapping(message_field(holder, "provider_specific_fields")) or {}
    return MappingProxyType({key: fields[key] for key in _SERVER_CALL_FIELD_KEYS if fields.get(key)})


def is_signed_or_visible_thinking_block(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    return (
        fields is not None
        and fields.get("type") == "thinking"
        and bool(fields.get("thinking") or fields.get("signature"))
    )


def message_dict_with_server_tool_calls(message: object) -> object:
    mapping: Final = validated_object_mapping(message)
    server_tool_calls: Final = anthropic_server_tool_call_params(message)
    if mapping is None or not server_tool_calls:
        return message
    return {**mapping, "tool_calls": [*server_tool_calls, *parts_of(mapping.get("tool_calls"))]}


def _server_tool_call_param(tool_call: object) -> ChatCompletionAssistantToolCall | None:
    try:
        call: Final = _SERVER_TOOL_CALL_ADAPTER.validate_python(tool_call)
    except ValidationError:
        return None
    return call if _server_tool_call_id(call).startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX) else None


def message_dict_with_server_tool_calls_split_out(message: object) -> object:
    mapping: Final = validated_object_mapping(message)
    tool_calls: Final = parts_of(mapping.get("tool_calls")) if mapping is not None else ()
    server_tool_calls: Final = tuple(
        call for tool_call in tool_calls if (call := _server_tool_call_param(tool_call)) is not None
    )
    if mapping is None or not server_tool_calls:
        return message
    fields: Final = validated_object_mapping(mapping.get("provider_specific_fields")) or {}
    changed: Final = changed_server_tool_call_arguments(anthropic_server_tool_call_params(message), server_tool_calls)
    client_tool_calls: Final = [tool_call for tool_call in tool_calls if _server_tool_call_param(tool_call) is None]
    return {
        **mapping,
        "tool_calls": client_tool_calls or None,
        "provider_specific_fields": {
            **fields,
            "server_tool_calls": list(server_tool_calls),
            **(
                {
                    "web_search_calls": _rewritten_web_search_calls(
                        fields["web_search_calls"], changed, _with_hosted_web_call_arguments
                    )
                }
                if changed and fields.get("web_search_calls") is not None
                else {}
            ),
        },
    }


def with_server_tool_call_arguments(
    call: ChatCompletionAssistantToolCall, arguments: str
) -> ChatCompletionAssistantToolCall:
    return ChatCompletionAssistantToolCall(
        id=call["id"],
        type=call["type"],
        function=ChatCompletionToolCallFunctionChunk(name=call["function"].get("name"), arguments=arguments),
    )


def write_anthropic_server_tool_calls(
    holder: Message | Delta, rewritten: tuple[ChatCompletionAssistantToolCall, ...]
) -> None:
    original: Final = anthropic_server_tool_call_params(holder)
    if rewritten == original:
        return
    holder.provider_specific_fields = {  # rebind-ok: a guardrail rewrite must land on the message it scanned
        **(holder.provider_specific_fields or {}),
        "server_tool_calls": list(rewritten),
    }
    write_anthropic_hosted_web_call_arguments(holder, changed_server_tool_call_arguments(original, rewritten))


def write_request_server_tool_calls(message: object, rewritten: tuple[ChatCompletionAssistantToolCall, ...]) -> None:
    original: Final = anthropic_server_tool_call_params(message)
    if rewritten == original:
        return
    write_request_hosted_web_call_arguments(message, changed_server_tool_call_arguments(original, rewritten))
    fields: Final = validated_object_mapping(message_field(message, "provider_specific_fields")) or {}
    if not isinstance(message, dict):
        return
    message["provider_specific_fields"] = {  # rebind-ok: a guardrail rewrite must land on the request it scanned
        **fields,
        "server_tool_calls": list(rewritten),
    }


def write_request_hosted_web_call_arguments(message: object, arguments_by_tool_id: Mapping[str, str]) -> None:
    fields: Final = validated_object_mapping(message_field(message, "provider_specific_fields"))
    if not arguments_by_tool_id or not isinstance(message, dict) or fields is None:
        return
    if fields.get("web_search_calls") is None:
        return
    message["provider_specific_fields"] = {  # rebind-ok: a rewritten call's hosted copy must not keep its old input
        **fields,
        "web_search_calls": _rewritten_web_search_calls(
            fields["web_search_calls"], arguments_by_tool_id, _jsonable_hosted_web_call
        ),
    }


def _server_tool_call_id(call: ChatCompletionAssistantToolCall) -> str:
    return call["id"] or ""


def _server_tool_call_arguments(call: ChatCompletionAssistantToolCall) -> str:
    return call["function"].get("arguments") or ""


def changed_server_tool_call_arguments(
    original: Sequence[ChatCompletionAssistantToolCall], rewritten: Sequence[ChatCompletionAssistantToolCall]
) -> Mapping[str, str]:
    original_arguments: Final = MappingProxyType(
        {_server_tool_call_id(call): _server_tool_call_arguments(call) for call in original}
    )
    return MappingProxyType(
        {
            _server_tool_call_id(call): _server_tool_call_arguments(call)
            for call in rewritten
            if _server_tool_call_arguments(call) != original_arguments.get(_server_tool_call_id(call))
        }
    )


def write_anthropic_hosted_web_call_arguments(holder: Message | Delta, arguments_by_tool_id: Mapping[str, str]) -> None:
    fields: Final[Mapping[str, object]] = holder.provider_specific_fields or {}
    if not arguments_by_tool_id or not fields or fields.get("web_search_calls") is None:
        return
    holder.provider_specific_fields = {  # rebind-ok: the hosted copy of a rewritten call must not keep its old input
        **fields,
        "web_search_calls": _rewritten_web_search_calls(
            fields["web_search_calls"], arguments_by_tool_id, _with_hosted_web_call_arguments
        ),
    }


def _rewritten_web_search_calls(
    calls: object,
    arguments_by_tool_id: Mapping[str, str],
    rewrite: Callable[[object, Mapping[str, str]], object],
) -> object:
    mapping: Final = validated_object_mapping(calls)
    if mapping is not None:
        return {key: rewrite(call, arguments_by_tool_id) for key, call in mapping.items()}
    if not isinstance(calls, list):
        return calls
    return [rewrite(call, arguments_by_tool_id) for call in parts_of(calls)]


def _jsonable_hosted_web_call(item: object, arguments_by_tool_id: Mapping[str, str]) -> object:
    call: Final = _with_hosted_web_call_arguments(item, arguments_by_tool_id)
    if not isinstance(call, ResponseFunctionWebSearch):
        return call
    return _DECODED_JSON.validate_python(_WEB_SEARCH_CALL_ADAPTER.dump_python(call, mode="json", exclude_none=True))


def _with_hosted_web_call_arguments(item: object, arguments_by_tool_id: Mapping[str, str]) -> object:
    try:
        call: Final = _WEB_SEARCH_CALL_ADAPTER.validate_python(item)
    except ValidationError:
        return item
    arguments: Final = arguments_by_tool_id.get(web_search_call_tool_id(call.id) or "")
    if arguments is None:
        return item
    return call.model_copy(update={"action": with_hosted_web_tool_arguments(call.action, arguments)})


def without_anthropic_server_tool_calls(holder: Message, tool_ids: frozenset[str]) -> None:
    fields: Final[Mapping[str, object]] = holder.provider_specific_fields or {}
    holder.provider_specific_fields = {  # rebind-ok: a denied call must leave every copy of the message it was on
        **fields,
        "server_tool_calls": [
            call for call in anthropic_server_tool_call_params(holder) if _server_tool_call_id(call) not in tool_ids
        ],
        **(
            {"web_search_calls": _web_search_calls_without(fields["web_search_calls"], tool_ids)}
            if fields.get("web_search_calls") is not None
            else {}
        ),
    }


def _web_search_calls_without(calls: object, tool_ids: frozenset[str]) -> object:
    mapping: Final = validated_object_mapping(calls)
    if mapping is not None:
        return {key: call for key, call in mapping.items() if _hosted_web_call_tool_id(call) not in tool_ids}
    items: Final = validated_object_list(calls)
    if items is None:
        return calls
    return [call for call in items if _hosted_web_call_tool_id(call) not in tool_ids]


def _hosted_web_call_tool_id(item: object) -> str | None:
    try:
        return web_search_call_tool_id(_WEB_SEARCH_CALL_ADAPTER.validate_python(item).id)
    except ValidationError:
        return None


def write_anthropic_server_tool_call_arguments(holder: Message | Delta, index: int, arguments: str) -> None:
    write_anthropic_server_tool_calls(
        holder,
        tuple(
            with_server_tool_call_arguments(call, arguments) if call_index == index else call
            for call_index, call in enumerate(anthropic_server_tool_call_params(holder))
        ),
    )


def _message_tool_call_from_params(call: ChatCompletionAssistantToolCall) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(id=call["id"], type=call["type"], function=dict(call["function"]))


def _client_message_tool_call(
    tool_call: object,
) -> ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall | None:
    match tool_call:
        case ChatCompletionMessageToolCall() | ChatCompletionMessageCustomToolCall():
            return tool_call
        case _:
            try:
                fields: Final = _TOOL_CALL_FIELDS_ADAPTER.validate_python(tool_call)
                return chat_completion_tool_call_from_dict(
                    MappingProxyType({key: value for key, value in fields.items() if key != "custom"})
                    if fields.get("type") == "function"
                    else fields
                )
            except (TypeError, ValidationError):
                return None


def tool_call_is_rebuilt_as_server_tool_use(
    tool_call_id: object, provider_specific_fields: object, answered_tool_ids: Container[str] = frozenset()
) -> bool:
    if (
        not isinstance(tool_call_id, str)
        or not tool_call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX)
        or tool_call_id in answered_tool_ids
        or provider_specific_fields is None
    ):
        return False
    fields: Final = validated_object_mapping(provider_specific_fields)
    if fields is None:
        return False
    return (
        find_anthropic_server_tool_result(
            tool_call_id,
            validated_object_list(fields.get("web_search_results")),
            validated_object_list(fields.get("tool_results")),
        )
        is not None
    )


def _render_web_search_results(
    query: str, results: tuple[_ReplayedWebSearchResult, ...] | _ReplayedWebSearchToolResultError
) -> str:
    header: Final = f"Web search results for '{query}':" if query else "Web search results:"
    if isinstance(results, _ReplayedWebSearchToolResultError):
        return f"{header}\n\nSearch failed: {results.error_code or 'unavailable'}"
    if not results:
        return f"{header}\n\nNo results were returned."
    body: Final = "\n\n".join(
        "\n".join(
            line
            for line in (
                f"Title: {result.title}" if result.title else "",
                f"URL: {result.url}" if result.url else "",
                f"Snippet: {result.snippet}" if result.snippet else "",
            )
            if line
        )
        for result in results
    )
    return f"{header}\n\n{body}" if body else header


def _rewrite_replayed_web_search_block(
    block: object,
    flattenable: Mapping[str, _ReplayedWebSearchToolResult],
    queries: Mapping[str, str],
) -> object | None:
    parsed_result: Final = _flattenable_web_search_tool_result(block)
    if parsed_result is not None:
        return _TextBlock(
            text=_render_web_search_results(queries.get(parsed_result.tool_use_id, ""), parsed_result.content)
        ).model_dump()
    parsed_use: Final = _replayed_server_tool_use(block)
    if parsed_use is not None and parsed_use.id in flattenable:
        return None
    return block


def _flatten_web_search_results_in_message(message: object) -> object:
    if not isinstance(message, Mapping) or not isinstance(message.get("content"), Sequence):
        return message
    content: Final = message["content"]
    if isinstance(content, str):
        return message
    flattenable: Final = MappingProxyType(
        {
            parsed.tool_use_id: parsed
            for parsed in (_flattenable_web_search_tool_result(block) for block in content)
            if parsed is not None
        }
    )
    if not flattenable:
        return message
    queries: Final = MappingProxyType(
        {
            parsed.id: parsed.input.query
            for parsed in (_replayed_server_tool_use(block) for block in content)
            if parsed is not None
        }
    )
    rewritten: Final = tuple(_rewrite_replayed_web_search_block(block, flattenable, queries) for block in content)
    return {**message, "content": [b for b in rewritten if b is not None]}


def flatten_unencrypted_web_search_results_in_anthropic_messages(
    messages: Sequence[object],
) -> list[Any]:
    """
    Return a new message list with replayed ``web_search_tool_result`` blocks that
    carry no ``encrypted_content`` rewritten into plain ``text`` blocks holding the
    same title / url / snippet evidence.

    ``encrypted_content`` is an opaque blob only Anthropic's own search backend can
    mint, so blocks synthesized by LiteLLM (websearch interception against a search
    provider) are rejected with ``Invalid encrypted_content in search_result block``
    when a native client loops them back as history. Flattening them keeps the
    evidence in the conversation instead of 400ing the follow-up turn, and leaves
    genuine Anthropic-issued blocks untouched.
    """
    return [_flatten_web_search_results_in_message(m) for m in messages]


def _without_provider_specific_fields(block: object) -> object:
    if not isinstance(block, dict) or "provider_specific_fields" not in block:
        return block
    return {k: v for k, v in block.items() if k != "provider_specific_fields"}


def _strip_provider_specific_fields_in_message(message: object) -> object:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return message
    content: Final = [_without_provider_specific_fields(b) for b in message["content"]]
    return {**message, "content": content}


def strip_provider_specific_fields_from_anthropic_messages(
    messages: Sequence[object],
) -> Sequence[object]:
    return [_strip_provider_specific_fields_in_message(m) for m in messages]


def _normalized_cache_control(cache_control: object) -> dict[str, str] | None:  # mutable-ok: JSON wire format
    if not isinstance(cache_control, Mapping):
        return None
    cache_type: Final = cache_control.get("type")
    return {"type": cache_type if isinstance(cache_type, str) else "ephemeral"}


def _with_portable_cache_control(block: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: JSON wire format
    if "cache_control" not in block:
        return dict(block)
    normalized: Final = _normalized_cache_control(block["cache_control"])
    rest: Final = {key: value for key, value in block.items() if key != "cache_control"}
    return rest if normalized is None else {**rest, "cache_control": normalized}


def _with_portable_cache_control_in_blocks(blocks: object) -> object:
    if isinstance(blocks, str) or not isinstance(blocks, Sequence):
        return blocks
    return [_with_portable_cache_control(block) if isinstance(block, Mapping) else block for block in blocks]


def _with_portable_cache_control_in_content_block(block: object) -> object:
    if not isinstance(block, Mapping):
        return block
    portable: Final = _with_portable_cache_control(block)
    if portable.get("type") != "tool_result" or "content" not in portable:
        return portable
    return {
        **portable,
        "content": _with_portable_cache_control_in_blocks(portable["content"]),
    }


def _with_portable_cache_control_in_message(message: object) -> object:
    if not isinstance(message, Mapping) or "content" not in message:
        return message
    content: Final = message["content"]
    if isinstance(content, str) or not isinstance(content, Sequence):
        return message
    return {
        **message,
        "content": [_with_portable_cache_control_in_content_block(block) for block in content],
    }


def _with_portable_cache_control_in_messages(messages: object) -> object:
    if isinstance(messages, str) or not isinstance(messages, Sequence):
        return messages
    return [_with_portable_cache_control_in_message(message) for message in messages]


def _with_portable_cache_control_in_scoped_value(key: str, value: object) -> object:
    match key:
        case "system" | "tools":
            return _with_portable_cache_control_in_blocks(value)
        case "messages":
            return _with_portable_cache_control_in_messages(value)
        case _:
            return value


def normalize_cache_control_in_anthropic_payload(
    payload: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: JSON wire format
    """
    Return a copy of an Anthropic /v1/messages payload with every
    ``cache_control`` entry reduced to ``{"type": <its type, or "ephemeral">}``
    at the places the Messages API defines it: the request itself, system
    blocks, tools, message content blocks, and ``tool_result`` content blocks.
    Application data such as ``tool_use.input`` and tool ``input_schema`` is
    never touched, even when it happens to contain a ``cache_control`` key.

    Anthropic itself accepts prompt-caching extensions such as ``ttl``, but
    strict non-Anthropic implementations of the Messages API validate the field
    literally and reject the whole request (``cache_control.ttl: 1h is not
    supported``, ``cache_control.type is required``), which 400s clients like
    Claude Code that send cache hints. Non-dict ``cache_control`` values are
    dropped entirely. The caller's payload is never mutated.
    """
    portable: Final = _with_portable_cache_control(payload)
    return {key: _with_portable_cache_control_in_scoped_value(key, value) for key, value in portable.items()}


_ANTHROPIC_RATELIMIT_TO_OPENAI_HEADERS: Final = MappingProxyType(
    {
        "anthropic-ratelimit-requests-limit": "x-ratelimit-limit-requests",
        "anthropic-ratelimit-requests-remaining": "x-ratelimit-remaining-requests",
        "anthropic-ratelimit-tokens-limit": "x-ratelimit-limit-tokens",
        "anthropic-ratelimit-tokens-remaining": "x-ratelimit-remaining-tokens",
    }
)


def process_anthropic_headers(headers: httpx.Headers | Mapping[str, str]) -> dict[str, str]:
    llm_response_headers: Final = {f"llm_provider-{name}": value for name, value in headers.items()}
    provider_openai_headers: Final = {name: value for name, value in headers.items() if name in OPENAI_RESPONSE_HEADERS}
    mapped_openai_headers: Final = {
        openai_name: headers[anthropic_name]
        for anthropic_name, openai_name in _ANTHROPIC_RATELIMIT_TO_OPENAI_HEADERS.items()
        if anthropic_name in headers
    }
    return {**llm_response_headers, **provider_openai_headers, **mapped_openai_headers}


def _anthropic_model_entry(
    model: ModelInfoResponse,
    created_at: str,
    display_names: Mapping[str, str],
    listed_ids: Mapping[str, str],
    descriptions: Mapping[str, str],
) -> Mapping[str, object]:
    listed_id: Final = listed_ids.get(model["id"])
    description: Final = descriptions.get(model["id"])
    source: Final[Mapping[str, object]] = (
        MappingProxyType({"source_model": model["id"]}) if listed_id is not None else MappingProxyType({})
    )
    return {
        "type": "model",
        "id": listed_id or model["id"],
        **source,
        "display_name": display_names.get(model["id"], model["id"]),
        **({"description": description} if description is not None else {}),
        "created_at": created_at,
        "max_input_tokens": model.get("max_input_tokens"),
        "max_tokens": model.get("max_output_tokens"),
    }


def create_anthropic_model_list_response(
    models: Sequence[ModelInfoResponse],
    display_names: Mapping[str, str] = MappingProxyType({}),
    listed_ids: Mapping[str, str] = MappingProxyType({}),
    *,
    descriptions: Mapping[str, str] = MappingProxyType({}),
) -> Mapping[str, object]:
    """Build the Anthropic-native /v1/models envelope.

    Clients that send an anthropic-version header parse the Anthropic Models API
    shape (type/display_name/created_at plus has_more/first_id/last_id) and filter
    the list themselves, so every model is returned here. The token limits carry
    over from the OpenAI-shaped listing, named as the Messages API names them, and
    are always present because the vendor shape declares them nullable, not optional.
    display_names maps a listed model id to a configured human-readable name; ids
    without an entry fall back to the id itself, matching the vendor behavior.
    listed_ids maps a model id to the id the caller should see it under (the Claude
    Code view); ids without an entry are listed as they are
    """
    created_at: Final = (
        datetime.fromtimestamp(DEFAULT_MODEL_CREATED_AT_TIME, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    )
    data: Final = [
        _anthropic_model_entry(model, created_at, display_names, listed_ids, descriptions) for model in models
    ]
    return {
        "data": data,
        "has_more": False,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }


class StopReasonFields(TypedDict, total=False):
    stop_reason: ReadOnly[object]
    stop_details: ReadOnly[object]


def _is_dict(value: object) -> bool:
    return isinstance(value, dict)


def _no_stop_fields() -> Mapping[str, object]:
    return {}


def _dict_or_empty(value: object) -> object:
    return value if _is_dict(value) else _no_stop_fields()


STOP_REASON_FIELDS: Final[TypeAdapter[StopReasonFields]] = TypeAdapter(
    Annotated[StopReasonFields, BeforeValidator(_dict_or_empty)]
)

_STOP_REASONS_KEPT_RAW: Final = frozenset({"refusal", "pause_turn", "schema_enforcement_failed"})


def stop_reason_provider_specific_fields(message: Mapping[str, object]) -> Mapping[str, object]:
    stop_reason: Final = message.get("stop_reason")
    stop_details: Final = message.get("stop_details")
    if stop_details is not None:
        return {"stop_reason": stop_reason, "stop_details": stop_details}
    if stop_reason in _STOP_REASONS_KEPT_RAW:
        return {"stop_reason": stop_reason}
    return {}


class _RefusalStopDetails(TypedDict, total=False):
    explanation: ReadOnly[object]


_REFUSAL_STOP_DETAILS: Final[TypeAdapter[_RefusalStopDetails]] = TypeAdapter(
    Annotated[_RefusalStopDetails, BeforeValidator(_dict_or_empty)]
)


class RefusalParams(TypedDict, total=False):
    refusal: ReadOnly[str]


def refusal_params(message: Mapping[str, object]) -> RefusalParams:
    if message.get("stop_reason") != "refusal":
        return {}
    explanation: Final = _REFUSAL_STOP_DETAILS.validate_python(message.get("stop_details")).get("explanation")
    return {"refusal": explanation} if isinstance(explanation, str) and explanation else {}


def supports_per_turn_effort(model: str, custom_llm_provider: str, litellm_params: object) -> bool:
    """Whether ``model`` takes ``output_config`` on a message. The deployment's ``model_info`` wins over the cost map."""
    from litellm.utils import deployment_model_info

    match deployment_model_info(litellm_params):
        case {"supports_per_turn_effort": bool(declared)}:
            return declared
        case _:
            return AnthropicModelInfo.supports_model_capability(model, "supports_per_turn_effort", custom_llm_provider)
