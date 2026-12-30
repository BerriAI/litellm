"""
This file contains common utils for anthropic calls.
"""

import copy
import json
import re
from collections.abc import Callable, Container, Mapping, MutableMapping, Sequence
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Final, Literal, TypeVar
from urllib.parse import quote, urlparse

import httpx
from pydantic import BeforeValidator, ConfigDict, Field, JsonValue, StrictBool, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.constants import (
    DEFAULT_MODEL_CREATED_AT_TIME,
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_file_ids_from_messages,
    is_encrypted_reasoning_block,
    is_unrendered_block,
    is_unsignable_thinking_block,
    native_redacted_thinking_data,
)
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    anthropic_tool_search_result,
    find_anthropic_server_tool_result,
    message_field,
    parts_of,
)
from litellm.llms.anthropic.wif import (
    aget_anthropic_wif_token,
    anthropic_base_without_chat_suffix,
    get_anthropic_wif_token,
    warn_if_static_credential_shadows_federation,
)
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.anthropic import (
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_HOSTED_TOOLS,
    ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA_HEADER,
    ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,
    ANTHROPIC_OAUTH_BETA_HEADER,
    ANTHROPIC_OAUTH_TOKEN_PREFIX,
    ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
    ANTHROPIC_TOOL_SEARCH_TOOL_TYPES,
    AllAnthropicPassThroughMessageValues,
    AllAnthropicToolsValues,
    AnthropicMcpServerTool,
    AnthropicMessagesToolChoice,
    AnthropicThinkingParam,
    AnthropicToolSearchToolResultBlock,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.auth.special_headers import SpecialHeaders
from litellm.types.proxy.model_listing import ModelInfoResponse
from litellm.types.utils import OPENAI_RESPONSE_HEADERS, LlmProviders

_MessageT = TypeVar("_MessageT")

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
        return raised
    return frame_error


_BEDROCK_VERSION_SUFFIX_RE: Final = re.compile(r"-v\d+(?::\d+)?$")
_INFERENCE_PROFILE_MINOR_RE: Final = re.compile(r":\d+$")
_DATED_RELEASE_SUFFIX_RE: Final = re.compile(r"-\d{8}$")
_DOTTED_VERSION_RE: Final = re.compile(r"(\d)\.(\d)")
_CLAUDE_CODE_BILLING_HEADER_PREFIX: Final = "x-anthropic-billing-header:"
_CLAUDE_CODE_BILLING_REQUIRED_KEYS: Final = frozenset({"cc_version", "cc_entrypoint"})
_CLAUDE_CODE_COUNTER_RE: Final = re.compile(r"\d{1,8}")
_CLAUDE_CODE_TAG_RE: Final = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")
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
        "cc_gateway": re.compile(r"1|env"),
    }
)
OBJECT_MAPPING_ADAPTER: Final = TypeAdapter(dict[object, object])
OBJECT_LIST_ADAPTER: Final = TypeAdapter(list[object])
_DECODED_JSON: Final = TypeAdapter(object)


_CLAUDE_CODE_USER_AGENT_PREFIXES: Final = ("claude-cli/", "claude-code/")


_CLAUDE_MODEL_PROVIDERS: Final = frozenset({"anthropic", "bedrock", "azure_ai", "vertex_ai"})


def is_claude_model_target(custom_llm_provider: str | None, model: str) -> bool:
    return "claude" in model.lower() and custom_llm_provider in _CLAUDE_MODEL_PROVIDERS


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
    upstream: Final = AnthropicModelInfo.get_api_base(api_base) if custom_llm_provider == "anthropic" else api_base
    return upstream is None or not replays_unsigned_thinking(upstream)


_ANY_MODEL_ANTHROPIC_PROTOCOL_ROUTES: Final = frozenset({"anthropic"})


def chat_target_keeps_unsigned_thinking(
    custom_llm_provider: str, model: str, base_model: str | None, api_base: str | None
) -> bool:
    return custom_llm_provider in _ANY_MODEL_ANTHROPIC_PROTOCOL_ROUTES and not any(
        verifies_claude_thinking_signatures(custom_llm_provider, name, api_base) for name in (model, base_model) if name
    )


def is_anthropic_messages_url(url: str) -> bool:
    """Check whether a URL addresses Anthropic's Messages API."""
    parsed_url: Final = urlparse(url)
    return parsed_url.hostname == "api.anthropic.com" or parsed_url.path.removesuffix("/").endswith("/v1/messages")


def _message_blocks(message: object) -> Sequence[object]:
    fields: Final = as_str_mapping(message)
    blocks: Final = validated_object_list(fields.get("content")) if fields is not None else None
    return blocks or ()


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


def requires_native_compaction_beta(
    custom_llm_provider: str,
    optional_params: Mapping[str, object],
    messages: Sequence[object],
) -> bool:
    return custom_llm_provider == "anthropic" and (
        optional_params.get("compaction") is not None
        or any(
            isinstance(block, Mapping)
            and block.get("type") == "compaction"
            and isinstance(block.get("signature"), str)
            and bool(block.get("signature"))
            for message in messages
            if isinstance(message, Mapping)
            for content in (message.get("content"),)
            if isinstance(content, (list, tuple))
            for block in content
        )
    )


def supports_anthropic_cache_control(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
    from litellm.utils import supports_prompt_caching

    try:
        provider: Final = custom_llm_provider if custom_llm_provider is not None else get_llm_provider(model=model)[1]
    except Exception:  # noqa: BLE001  # Optional caching must not block an unroutable request
        return False
    return (
        provider in ("anthropic", "bedrock", "vertex_ai", "azure_ai")
        and "claude" in model.lower()
        and supports_prompt_caching(model=model, custom_llm_provider=provider)
    )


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
    """A known field must hold its own shape. Any other `cc_` field may hold one short tag, never prose."""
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


def without_caller_credential_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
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
    if auth_header.startswith(f"Bearer {ANTHROPIC_OAUTH_TOKEN_PREFIX}"):
        api_key = auth_header.removeprefix("Bearer ")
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
        url=f"{api_base}/v1/models{query}",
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

    def is_thinking_display_updates_used(self, thinking: AnthropicThinkingParam | None) -> bool:
        if not isinstance(thinking, dict):
            return False
        return thinking.get("type") in ("adaptive", "enabled") and thinking.get("display") == "updates"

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

    def is_tool_search_used(self, tools: list | None) -> bool:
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

    def is_programmatic_tool_calling_used(self, tools: list | None) -> bool:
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

    def is_input_examples_used(self, tools: list | None) -> bool:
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
        optional_params: dict,
        model: str,
        param: str,
        value: Any,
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
                message=(
                    f"{model} does not support {param}={value}. {supported_hint}"
                    "To drop unsupported params, set `litellm.drop_params = True`."
                ),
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
    def _get_exact_model_capability(model: str, key: str) -> bool | None:
        """Read boolean capability ``key`` from the exact model-map entry only.

        Unlike ``_get_model_capability``, does not walk stripped provider aliases.
        Use when a feature is tied to a specific host (e.g. Anthropic API fast mode).
        """
        value: Final = litellm.model_cost.get(model, {}).get(key)
        return value if isinstance(value, bool) else None

    @staticmethod
    def supports_fast_mode(model: str, custom_llm_provider: str) -> bool:
        return (
            custom_llm_provider == "anthropic"
            and AnthropicModelInfo._get_exact_model_capability(model, "supports_fast_mode") is True
        )

    @staticmethod
    def _get_provider_resolved_capability(model: str, key: str, custom_llm_provider: str) -> bool | None:
        """Resolve boolean capability ``key`` for ``model`` under the caller's provider.

        Returns the flag when the provider-aware lookup resolves ``model`` to an
        entry (or fallback rule) that sets it explicitly, and ``None`` when the
        model does not resolve under that provider or the resolved entry has no
        opinion on ``key``.
        """
        from litellm.utils import get_model_info_helper

        try:
            resolved_model, resolved_provider, _, _ = litellm.get_llm_provider(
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
    def map_disabled_thinking(
        model: str,
        optional_params: MutableMapping[str, object],  # mutable-ok: in-place out-param, as in _maybe_drop_speed_param
        custom_llm_provider: str,
    ) -> None:
        thinking: Final = optional_params.get("thinking")
        if not isinstance(thinking, dict) or thinking.get("type") != "disabled":
            return
        if not AnthropicModelInfo._is_always_on_thinking_model(model, custom_llm_provider):
            return
        if AnthropicModelInfo.supports_model_capability(model, "supports_between_tools_thinking", custom_llm_provider):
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
        """Translate legacy ``thinking.type=enabled`` to adaptive for the
        adaptive-thinking models that reject it (4.7+ and the 5 families).
        Models flagged ``supports_legacy_thinking`` (the 4.6 family) accept the
        legacy shape natively, so it is forwarded verbatim and the caller's
        ``budget_tokens`` cap keeps applying. Caller-provided
        ``output_config.effort`` is never overridden.
        """
        if not AnthropicModelInfo._is_adaptive_thinking_model(model, custom_llm_provider):
            return
        if AnthropicModelInfo._supports_legacy_thinking(model, custom_llm_provider):
            return
        thinking: Final = validated_object_mapping(optional_params.get("thinking"))
        if thinking is None or thinking.get("type") != "enabled":
            return

        budget_tokens: Final = thinking.get("budget_tokens") or 0
        effort: Final = AnthropicModelInfo._legacy_budget_to_effort(
            model=model,
            budget_tokens=int(budget_tokens) if isinstance(budget_tokens, (int, float, str)) else 0,
            custom_llm_provider=custom_llm_provider,
        )
        existing_output_config: Final = optional_params.get("output_config")
        display: Final = thinking.get("display")
        supported_display: Final = {"display": display} if display in ("summarized", "omitted") else {}
        carried_keys: Final = carried_thinking_keys(
            thinking, rebuilt_keys=frozenset(("type", "budget_tokens", "display")), drop_params=drop_params
        )
        optional_params["thinking"] = {**carried_keys, "type": "adaptive", **supported_display}
        optional_params["output_config"] = {
            "effort": effort,
            **(existing_output_config if isinstance(existing_output_config, dict) else MappingProxyType({})),
        }

    @staticmethod
    def _legacy_budget_to_effort(model: str, budget_tokens: int, custom_llm_provider: str) -> str:
        if budget_tokens >= DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET and (
            AnthropicModelInfo._supports_model_capability(model, "supports_xhigh_reasoning_effort", custom_llm_provider)
        ):
            return "xhigh"
        if budget_tokens >= DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET:
            return "high"
        if budget_tokens >= DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET:
            return "medium"
        return "low"

    def is_effort_used(
        self,
        optional_params: dict | None,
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

    def is_code_execution_tool_used(self, tools: list | None) -> bool:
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

    def is_container_with_skills_used(self, optional_params: dict | None) -> bool:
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

    def get_computer_tool_beta_header(self, computer_tool_version: str) -> str:
        """
        Get the appropriate beta header for a given computer tool version.

        Args:
            computer_tool_version: The computer tool version (e.g., 'computer_20250124', 'computer_20241022')

        Returns:
            The corresponding beta header string
        """
        computer_tool_beta_mapping: Final = {
            "computer_20250124": "computer-use-2025-01-24",
            "computer_20241022": "computer-use-2024-10-22",
        }
        return computer_tool_beta_mapping.get(
            computer_tool_version,
            "computer-use-2024-10-22",  # Default fallback
        )

    def get_anthropic_beta_list(
        self,
        model: str,
        optional_params: dict | None = None,
        computer_tool_used: str | None = None,
        prompt_caching_set: bool = False,
        file_id_used: bool = False,
        mcp_server_used: bool = False,
        *,
        custom_llm_provider: str,
        is_mid_conversation_output_config_used: bool = False,
        is_thinking_display_updates_used: bool = False,
        is_mid_conversation_tool_change_used: bool = False,
    ) -> list[str]:
        """
        Get list of common beta headers based on the features that are active.

        Returns:
            List of beta header strings
        """
        from litellm.types.llms.anthropic import ANTHROPIC_EFFORT_BETA_HEADER

        betas: Final = []

        # Detect features
        effort_used: Final = self.is_effort_used(optional_params, model, custom_llm_provider=custom_llm_provider)

        if effort_used:
            betas.append(ANTHROPIC_EFFORT_BETA_HEADER)  # effort-2025-11-24

        if computer_tool_used:
            beta_header: Final = self.get_computer_tool_beta_header(computer_tool_used)
            betas.append(beta_header)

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

        thinking_display_betas: Final = (
            (ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,) if is_thinking_display_updates_used else ()
        )
        tool_change_betas: Final = (
            (ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,) if is_mid_conversation_tool_change_used else ()
        )
        return list(set(betas).union(thinking_display_betas, tool_change_betas))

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
        is_thinking_display_updates_used: bool = False,
        is_mid_conversation_tool_change_used: bool = False,
        wif_minted: bool = False,
    ) -> dict:
        betas: Final = set()
        # Anthropic no longer requires the prompt-caching beta header
        # Prompt caching now works automatically when cache_control is used in messages
        # Reference: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
        if computer_tool_used:
            beta_header: Final = self.get_computer_tool_beta_header(computer_tool_used)
            betas.add(beta_header)
        # if pdf_used:
        #     betas.add("pdfs-2024-09-25")
        if file_id_used:
            betas.add("files-api-2025-04-14")
            betas.add("code-execution-2025-05-22")
        if mcp_server_used:
            betas.add("mcp-client-2025-04-04")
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
            (ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,) if is_thinking_display_updates_used else (),
            (ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,) if is_mid_conversation_tool_change_used else (),
        )

        # Don't send any beta headers to Vertex, except web search which is required
        if is_vertex_request is True:
            # Vertex AI requires web search beta header for web search to work
            if web_search_tool_used:
                from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES

                headers["anthropic-beta"] = ANTHROPIC_BETA_HEADER_VALUES.WEB_SEARCH_2025_03_05.value
        elif len(all_betas) > 0:
            headers["anthropic-beta"] = ",".join(all_betas)

        return headers

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        params_mapping: Final = litellm_params if isinstance(litellm_params, dict) else None
        if api_base is None and params_mapping is not None:
            api_base = params_mapping.get("api_base")
        use_bearer_for_custom_base: Final[bool] = bool(
            params_mapping is not None and params_mapping.get("use_bearer_for_custom_base", False)
        )
        # Check for Anthropic OAuth token in headers
        headers, api_key = optionally_handle_anthropic_oauth(headers=headers, api_key=api_key)
        api_key = AnthropicModelInfo.get_api_key(api_key)
        # Resolve auth_token from ANTHROPIC_AUTH_TOKEN if api_key is not set
        auth_token: str | None = None
        if api_key is None:
            auth_token = AnthropicModelInfo.get_auth_token()
        if (api_key is not None or auth_token is not None) and config_allows_workload_identity(self):
            warn_if_static_credential_shadows_federation(params_mapping, model)
        wif_token: Final = (
            get_anthropic_wif_token(params_mapping, api_base, model)
            if api_key is None and auth_token is None and config_allows_workload_identity(self)
            else None
        )
        wif_minted: Final = wif_token is not None
        resolved_api_key: Final = wif_token if wif_token is not None else api_key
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
        user_anthropic_beta_headers: Final = self._get_user_anthropic_beta_headers(
            anthropic_beta_header=headers.get("anthropic-beta")
        )
        anthropic_headers: Final = self.get_anthropic_headers(
            computer_tool_used=computer_tool_used,
            prompt_caching_set=prompt_caching_set,
            pdf_used=pdf_used,
            api_key=resolved_api_key,
            auth_token=auth_token,
            file_id_used=file_id_used,
            is_mid_conversation_output_config_used=is_mid_conversation_output_config_used,
            is_thinking_display_updates_used=self.is_thinking_display_updates_used(optional_params.get("thinking")),
            is_mid_conversation_tool_change_used=self.is_mid_conversation_tool_change_used(messages),
            web_search_tool_used=web_search_tool_used,
            is_vertex_request=optional_params.get("is_vertex_request", False),
            user_anthropic_beta_headers=user_anthropic_beta_headers,
            mcp_server_used=mcp_server_used,
            tool_search_used=tool_search_used,
            programmatic_tool_calling_used=programmatic_tool_calling_used,
            input_examples_used=input_examples_used,
            effort_used=effort_used,
            code_execution_tool_used=code_execution_tool_used,
            container_with_skills_used=container_with_skills_used,
            api_base=api_base,
            use_bearer_for_custom_base=use_bearer_for_custom_base,
            wif_minted=wif_minted,
        )

        caller_headers: Final = without_caller_credential_headers(headers) if wif_minted else headers

        return {**caller_headers, **anthropic_headers}

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        from litellm.secret_managers.main import get_secret_str

        return (
            api_base
            or get_secret_str("ANTHROPIC_API_BASE")
            or get_secret_str("ANTHROPIC_BASE_URL")
            or "https://api.anthropic.com"
        )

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
        resolved_api_base: Final = AnthropicModelInfo.get_api_base(api_base)
        auth_header: Final = AnthropicModelInfo.get_auth_header(
            api_key,
            resolved_api_base,
            litellm_params=litellm_params,
            allow_workload_identity=config_allows_workload_identity(self),
        )
        if resolved_api_base is None or auth_header is None:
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


def strip_advisor_blocks_from_messages(messages: list[_MessageT], replace_with_text: bool = False) -> list[_MessageT]:
    """
    Remove (or replace) server_tool_use (name='advisor') and advisor_tool_result blocks
    from assistant message content.

    Prevents Anthropic 400 invalid_request_error: if advisor_tool_result blocks
    exist in history but the advisor tool is not in the tools array, the API rejects
    the request. This happens when the user has removed the advisor tool for cost
    control or on a follow-up turn.

    Args:
        messages: Conversation history to process (mutated in-place).
        replace_with_text: When True, replace the advisor exchange with an
            <advisor_feedback> text block so the executor retains the semantic
            context of what the advisor said.  When False (default), strip silently.
    """
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue

        # Collect advisor server_tool_use ids and their advice text (for replace mode).
        advisor_id_to_text: dict = {}
        for block in content:
            if isinstance(block, dict) and block.get("type") == "server_tool_use" and block.get("name") == "advisor":
                bid = block.get("id")
                if bid:
                    advisor_id_to_text[bid] = None  # text filled in below

        if not advisor_id_to_text:
            continue

        # If replacing, collect the advisor response text from advisor_tool_result blocks.
        if replace_with_text:
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "advisor_tool_result"
                    and block.get("tool_use_id") in advisor_id_to_text
                ):
                    raw = block.get("content") or ""
                    text = (
                        raw
                        if isinstance(raw, str)
                        else next(
                            (b.get("text", "") for b in raw if isinstance(b, dict) and b.get("type") == "text"),
                            "",
                        )
                    )
                    advisor_id_to_text[block["tool_use_id"]] = text

        new_content = []
        for block in content:
            if not isinstance(block, dict):
                new_content.append(block)
                continue
            is_advisor_use = (
                block.get("type") == "server_tool_use"
                and block.get("name") == "advisor"
                and block.get("id") in advisor_id_to_text
            )
            is_advisor_result = (
                block.get("type") == "advisor_tool_result" and block.get("tool_use_id") in advisor_id_to_text
            )
            if is_advisor_use:
                if replace_with_text:
                    advice = advisor_id_to_text.get(block.get("id")) or ""
                    if advice:
                        new_content.append(
                            {
                                "type": "text",
                                "text": f"<advisor_feedback>\n{advice}\n</advisor_feedback>",
                            }
                        )
                # else: drop silently
            elif is_advisor_result:
                pass  # always drop — replaced above (or stripped)
            else:
                new_content.append(block)

        message["content"] = new_content
    return messages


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
            return message_field(block, "id") in stale_ids
        case "tool_search_tool_result":
            return message_field(block, "tool_use_id") in stale_ids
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
    """
    if not error_text:
        return False
    if is_anthropic_invalid_thinking_signature_error(error_text):
        return True
    lower: Final = error_text.lower()
    return "thinking" in lower and "must contain thinking" in lower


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


def is_anthropic_thinking_binding_mismatch_error(error_text: str) -> bool:
    """messages.N.content.M: Invalid `signature` in `thinking` block. The block is bound to a different conversation."""
    return "bound to a different conversation" in error_text.lower()


def anthropic_request_errors_on_thinking_binding_mismatch(request_body: object) -> bool:
    """``thinking.block_binding.prefix_mismatch_behavior: error`` is the caller asking
    for the 400, so a retry that strips thinking must not override it."""
    body: Final = validated_object_mapping(request_body)
    thinking: Final = validated_object_mapping(body.get("thinking")) if body is not None else None
    binding: Final = validated_object_mapping(thinking.get("block_binding")) if thinking is not None else None
    return binding is not None and binding.get("prefix_mismatch_behavior") == "error"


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


def _replayable_message(message: dict) -> dict | None:  # mutable-ok: Anthropic message payload shape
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
    messages: Sequence[dict],  # mutable-ok: Anthropic message payload shape
) -> list[dict]:  # mutable-ok: AnthropicMessagesRequest.messages is typed list[dict]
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
    match params:
        case {"thinking": {"type": "between_tools"}}:
            return False
        case {"thinking": {"type": "disabled"}} | {"reasoning_effort": "none"}:
            return _requests_thinking(params) or AnthropicModelInfo.supports_model_capability(
                model, "thinking_always_on", custom_llm_provider
            )
        case _:
            return _requests_thinking(params) or AnthropicModelInfo.thinks_by_default(model, custom_llm_provider)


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
    from litellm.llms.anthropic.pass_through.messages.transformation import AnthropicMessagesConfig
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


def _mapping_field(params: Mapping[str, object], key: str, field: str) -> object:
    value: Final = params.get(key)
    return OBJECT_MAPPING_ADAPTER.validate_python(value).get(field) if isinstance(value, dict) else None


def _requests_thinking(params: Mapping[str, object]) -> bool:
    match params:
        case {"thinking": True | {"type": "enabled" | "adaptive"}}:
            return True
        case {"reasoning_effort": str() as effort}:
            return effort != "none"
        case _:
            return False


def _effort_decides_thinking(params: Mapping[str, object], model: str, custom_llm_provider: str) -> bool:
    if _mapping_field(params, "output_config", "effort") is None:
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


def strips_thinking_from_anthropic_messages_request(request_body: Mapping[object, object]) -> bool:
    messages: Final = as_object_list(request_body.get("messages"))
    drops_thinking: Final = "thinking" in request_body and not has_clear_thinking_edit(request_body)
    return drops_thinking or (
        messages is not None and strip_thinking_blocks_from_anthropic_messages(messages) != messages
    )


_DROP_ANTHROPIC_MESSAGE: Final = object()


def _strip_empty_content_blocks_from_message(message: object) -> object:
    mapping: Final = as_str_mapping(message)
    content: Final = None if mapping is None else as_object_list(mapping.get("content"))
    if mapping is None or content is None:
        return message
    from_user: Final = mapping.get("role") == "user"
    filtered: Final = [
        block
        for block in content
        if not _is_empty_text_block(block, from_user) and not is_empty_unsigned_thinking_block(block)
    ]
    if len(filtered) == len(content):
        return message
    return {**mapping, "content": filtered} if filtered else _DROP_ANTHROPIC_MESSAGE


def strip_empty_content_blocks_from_anthropic_messages(
    messages: Sequence[object],
) -> list[Any]:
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
) -> list[Any]:
    """
    Return a new message list with ``tool_use`` / ``server_tool_use`` ``id`` and
    ``tool_result`` ``tool_use_id`` values rewritten to satisfy Anthropic's
    ``^[a-zA-Z0-9_-]+$`` requirement.

    Cross-provider clients (e.g. Claude Code routed through kimi) may replay
    conversation history containing ids like ``functions.Bash:0`` with ``.``
    and ``:`` — valid on the upstream provider but rejected by Anthropic when
    the session is switched to a native Anthropic deployment.
    """
    out: Final[list[Any]] = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("content"), list):
            out.append(m)
            continue
        content = m["content"]
        new_content = [_sanitize_tool_use_id_content_block(b, rename) for b in content]
        if new_content == content:
            out.append(m)
        else:
            out.append({**m, "content": new_content})
    return out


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
    model: ModelInfoResponse, created_at: str, display_names: Mapping[str, str], listed_ids: Mapping[str, str]
) -> Mapping[str, object]:
    listed_id: Final = listed_ids.get(model["id"])
    source: Final[Mapping[str, object]] = (
        MappingProxyType({"source_model": model["id"]}) if listed_id is not None else MappingProxyType({})
    )
    return {
        "type": "model",
        "id": listed_id or model["id"],
        **source,
        "display_name": display_names.get(model["id"], model["id"]),
        "created_at": created_at,
        "max_input_tokens": model.get("max_input_tokens"),
        "max_tokens": model.get("max_output_tokens"),
    }


def create_anthropic_model_list_response(
    models: Sequence[ModelInfoResponse],
    display_names: Mapping[str, str] = MappingProxyType({}),
    listed_ids: Mapping[str, str] = MappingProxyType({}),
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
    data: Final = [_anthropic_model_entry(model, created_at, display_names, listed_ids) for model in models]
    return {
        "data": data,
        "has_more": False,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }


class RefusalStopFields(TypedDict, total=False):
    stop_reason: ReadOnly[object]
    stop_details: ReadOnly[object]


def _is_dict(value: object) -> bool:
    return isinstance(value, dict)


def _no_stop_fields() -> Mapping[str, object]:
    return {}


def _dict_or_empty(value: object) -> object:
    return value if _is_dict(value) else _no_stop_fields()


REFUSAL_STOP_FIELDS: Final[TypeAdapter[RefusalStopFields]] = TypeAdapter(
    Annotated[RefusalStopFields, BeforeValidator(_dict_or_empty)]
)


def refusal_provider_specific_fields(message: Mapping[str, object]) -> Mapping[str, object]:
    stop_reason: Final = message.get("stop_reason")
    stop_details: Final = message.get("stop_details")
    if stop_details is not None:
        return {"stop_reason": stop_reason, "stop_details": stop_details}
    if stop_reason == "refusal":
        return {"stop_reason": stop_reason}
    return {}
