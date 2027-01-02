"""
Translates from OpenAI's `/v1/chat/completions` to Databricks' `/chat/completions`
"""

import os
import re
from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import chain, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast, overload

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm.anthropic_beta_gated_fields import log_beta_gated_strips, strip_beta_gated_thinking
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM, RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    drops_unsupported_params,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    handle_invalid_parallel_tool_calls,
    should_convert_tool_call_to_json_mode,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    merge_consecutive_system_messages,
    strip_litellm_internal_message_fields,
    strip_name_from_message,
    strip_prefill_prefix_field,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    extract_reasoning_content,
    reasoning_content_from_thinking_blocks,
)
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.base_utils import (
    type_to_response_format_param,  # pyright: ignore[reportUnknownVariableType]  # base_utils helper returns an untyped dict
)
from litellm.llms.base_llm.chat.transformation import REQUEST_PARAMS, ChatCallTarget
from litellm.types.llms.anthropic import AllAnthropicToolsValues
from litellm.types.llms.databricks import (
    AllDatabricksContentValues,
    DatabricksChoice,
    DatabricksDelta,
    DatabricksFunction,
    DatabricksMessage,
    DatabricksResponse,
    DatabricksTool,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolChoiceFunctionParam,
    ChatCompletionToolChoiceObjectParam,
    ChatCompletionToolMessage,
    ChatCompletionToolParam,
    ImageURLListItem,
)
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Message,
    ModelResponse,
    ModelResponseStream,
    ProviderField,
    Usage,
)

from ...anthropic.chat.transformation import (
    REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT,
    AnthropicConfig,
    tools_without_unsupported_tool_search,
)
from ...openai.chat.gpt_transformation import names_claude
from ...openai_like.chat.transformation import OpenAILikeChatConfig
from ..common_utils import DATABRICKS_HOSTED_MODEL_PREFIXES, DatabricksBase, DatabricksException

_RESPONSE_FORMAT_ADAPTER: (  # mutable-ok: mirrors the dict return contract of get_json_schema_from_pydantic_object
    Final[TypeAdapter[dict[str, object] | None]]
) = TypeAdapter(dict[str, object] | None)
_TOOLS_ADAPTER: Final = TypeAdapter(list[object])


def _serves_logprobs(model: str) -> bool:
    from litellm.utils import supports_factory

    return supports_factory(model=model, custom_llm_provider="databricks", key="supports_logprobs")


def _without_text_completion_logprobs(
    params: Mapping[str, object], model: str, drop_params: bool
) -> Mapping[str, object]:
    count: Final = params.get("logprobs")
    if not isinstance(count, int) or isinstance(count, bool):
        return params
    if not drops_unsupported_params(drop_params):
        raise litellm.UnsupportedParamsError(
            status_code=400,
            message=f"databricks takes a boolean logprobs, not the text completion style integer, for model={model}. "
            + "To drop it, set `litellm.drop_params=True`.",
        )
    return {key: value for key, value in params.items() if key != "logprobs"}


def _is_bare_assistant_message(message_dict: Mapping[str, object]) -> bool:
    """Databricks rejects assistant messages with neither content nor tool calls, e.g. a replayed
    thinking-only turn once its `thinking_blocks` are stripped."""
    return message_dict.get("role") == "assistant" and not any(
        message_dict.get(key) for key in ("content", "tool_calls", "function_call")
    )


_OPENAI_PARTNER_MODEL_NAME: Final = re.compile(r"^(?:o[134](?:-|$)|gpt-(?!oss)|chatgpt)")
_HOSTED_MODEL_NAMESPACE: Final = re.compile(
    "^(?:" + "|".join(re.escape(prefix) for prefix in DATABRICKS_HOSTED_MODEL_PREFIXES) + ")+"
)


def _normalized_hosted_model_name(model: str) -> str:
    """Lowercase and strip Databricks's hosted-model namespaces so family checks run on the bare model name."""
    return _HOSTED_MODEL_NAMESPACE.sub("", model.lower())


def _is_openai_partner_model(normalized_model: str) -> bool:
    """OpenAI partner models (`gpt-*`, `o1/o3/o4-*`, `chatgpt*`) ride Databricks's OpenAI translator and
    reject replayed reasoning. `gpt-oss` is an open-weight hosted FMAPI model, not an OpenAI partner model,
    so the `gpt-` branch must not swallow it (nor `cohere`, which contains neither token at a boundary)."""
    return bool(_OPENAI_PARTNER_MODEL_NAME.match(_normalized_hosted_model_name(normalized_model)))


def _is_hosted_reasoning_model(normalized_model: str) -> bool:
    from litellm.utils import supports_reasoning

    bare: Final = _normalized_hosted_model_name(normalized_model)
    return bare.startswith("gpt-oss") or any(
        supports_reasoning(model=name, custom_llm_provider="databricks")
        for name in (normalized_model, f"databricks-{bare}")
    )


def _should_replay_reasoning_as_content_block(model: str) -> bool:
    """Only hosted models known to reason get prior reasoning replayed as a public `reasoning` content block.
    Text-only hosted models 400 on any non-text content part, Databricks's Claude and Gemini translators mint
    empty signatures for unsigned reasoning (which their upstreams 400 on), and OpenAI partner models and Grok
    reject replayed reasoning outright."""
    normalized: Final = model.lower()
    return (
        "claude" not in normalized
        and "gemini" not in normalized
        and "grok" not in normalized
        and not _is_openai_partner_model(normalized)
        and _is_hosted_reasoning_model(normalized)
    )


def _reasoning_text_to_replay(message: Mapping[str, object]) -> str | None:
    """The reasoning text an assistant turn carries, in the order LiteLLM decorates messages with it."""
    extra_fields: Final[Mapping[str, object]] = as_str_mapping(
        message.get("provider_specific_fields")
    ) or MappingProxyType({})
    for candidate in (message.get("reasoning_content"), extra_fields.get("reasoning_content")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    blocks: Final = as_object_list(message.get("thinking_blocks") or extra_fields.get("thinking_blocks"))
    if blocks is not None:
        readable: Final = tuple(fields for block in blocks if (fields := as_str_mapping(block)) is not None)
        text: Final = reasoning_content_from_thinking_blocks(
            cast(  # cast-ok: thinking blocks arrive untyped in provider messages; non-Mapping entries are dropped above
                "list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]",
                readable,
            )
        )
        if text.strip():
            return text
    return None


def _content_with_prepended_reasoning(
    content: object, blocks: Sequence[object] | None, reasoning_block: Mapping[str, object]
) -> Sequence[object] | None:
    """The assistant content with the reasoning block in front, or None when the shape is not replayable."""
    match content:
        case None | "":
            return (reasoning_block,)
        case str() as text:
            return (reasoning_block, {"type": "text", "text": text})
        case list() if blocks is not None:
            return (reasoning_block, *blocks)
        case _:
            return None


def _inject_reasoning_content_block(message_dict: Mapping[str, object]) -> Mapping[str, object]:
    """Prepend prior assistant reasoning as Databricks's public `reasoning` content block without mutating the input.

    Multi-turn reasoning models need their earlier reasoning replayed; a turn that already carries a
    `reasoning` block is left untouched so nothing is duplicated, and turns without usable reasoning
    pass through unchanged (empty strings never become empty reasoning blocks).
    """

    def _is_reasoning_block(block: object) -> bool:
        fields: Final = as_str_mapping(block)
        return fields is not None and fields.get("type") == "reasoning"

    blocks: Final = as_object_list(message_dict.get("content"))
    if blocks is not None and any(_is_reasoning_block(block) for block in blocks):
        return message_dict
    reasoning_text: Final = _reasoning_text_to_replay(message_dict)
    if not reasoning_text:
        return message_dict
    reasoning_block: Final = {"type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning_text}]}
    prepended: Final = _content_with_prepended_reasoning(message_dict.get("content"), blocks, reasoning_block)
    if prepended is None:
        return message_dict
    return {**message_dict, "content": [*prepended]}


_CONTENT_BLOCKS: Final = TypeAdapter(tuple[object, ...])


def _content_blocks(message: object) -> tuple[object, ...]:
    match message.model_dump(exclude_none=True) if isinstance(message, BaseModel) else message:
        case {"content": list() as content}:
            return _CONTENT_BLOCKS.validate_python(content)
        case _:
            return ()


def _plain_text(block: object) -> str | None:
    match block:
        case {"type": "text", "text": str() as text} if block == {"type": "text", "text": text}:
            return text
        case _:
            return None


def _plain_texts(message: Mapping[str, object]) -> tuple[str, ...]:
    blocks: Final = _content_blocks(message)
    texts: Final = tuple(text for block in blocks if (text := _plain_text(block)) is not None)
    return texts if len(texts) == len(blocks) else ()


def _collapse_single_text_block(message: Mapping[str, object]) -> Mapping[str, object]:
    match _plain_texts(message):
        case (text,):
            return {**message, "content": text}
        case _:
            return message


_TOOL_CALL_ENTRIES: Final = TypeAdapter(tuple[object, ...])


def _mapping_view(value: object) -> Mapping[str, object] | None:
    if isinstance(value, BaseModel):
        return as_str_mapping(value.model_dump(exclude_none=True))
    return as_str_mapping(value)


def _tool_call_entries(value: object) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        return ()
    return _TOOL_CALL_ENTRIES.validate_python(value)


def _is_empty_tool_call_arguments(arguments: object) -> bool:
    return arguments is None or (isinstance(arguments, str) and not arguments.strip())


def _tool_call_with_non_empty_arguments(tool_call: object) -> object:
    fields: Final = _mapping_view(tool_call)
    if fields is None:
        return tool_call
    function: Final = _mapping_view(fields.get("function"))
    if function is None:
        return tool_call
    if not _is_empty_tool_call_arguments(function.get("arguments")):
        return tool_call
    return {**fields, "function": {**function, "arguments": "{}"}}


def _normalize_empty_tool_call_arguments(message: Mapping[str, object]) -> Mapping[str, object]:
    tool_calls: Final = _tool_call_entries(message.get("tool_calls"))
    if not tool_calls:
        return message
    normalized: Final = tuple(_tool_call_with_non_empty_arguments(tool_call) for tool_call in tool_calls)
    if all(updated is original for updated, original in zip(normalized, tool_calls, strict=True)):
        return message
    return {**message, "tool_calls": list(normalized)}


def _without_text_cache_control(block: object) -> object:
    match block:
        case {"type": "text", "text": str() as text, "cache_control": object() as cache_control} if block == {
            "type": "text",
            "text": text,
            "cache_control": cache_control,
        }:
            return {"type": "text", "text": text}
        case _:
            return block


def _without_cache_control(message: AllMessageValues) -> AllMessageValues:
    uncached: Final = {key: value for key, value in message.items() if key != "cache_control"}
    match content := uncached.get("content"):
        case list():
            blocks: Final = [_without_text_cache_control(block) for block in _CONTENT_BLOCKS.validate_python(content)]
            return cast(AllMessageValues, {**uncached, "content": blocks})  # cast-ok: spread keeps the shape
        case _:
            return cast(AllMessageValues, uncached)  # cast-ok: only cache_control was left out


def _has_string_content(message: Mapping[str, object]) -> bool:
    return isinstance(message.get("content"), str)


def _is_system(message: Mapping[str, object]) -> bool:
    return message.get("role") == "system"


def _json_mode_message(message: AllMessageValues, drop_params: bool) -> AllMessageValues:
    candidate: Final = _without_cache_control(message) if drop_params else message
    texts: Final = _plain_texts(candidate)
    if "cache_control" in candidate or not (texts or _has_string_content(candidate)):
        return message
    if sum(1 for text in texts if text.strip()) < 2:
        return candidate
    return cast(AllMessageValues, {**candidate, "content": "".join(texts)})  # cast-ok: spread keeps the shape


def _is_dropped_on_send(message: Mapping[str, object], model: str) -> bool:
    """Predict whether `_transform_messages` drops this message, so json_object mode knows which trailing
    messages it may rewrite. A thinking-only assistant turn that would gain a replayed reasoning block is
    not dropped, so the prediction must mirror the injection exactly."""
    injected: Final = (
        _inject_reasoning_content_block(message)
        if message.get("role") == "assistant" and _should_replay_reasoning_as_content_block(model)
        else message
    )
    sanitized: Final = {**injected}
    _sanitize_empty_content(sanitized)
    return _is_bare_assistant_message(sanitized)


def _is_system_or_dropped(message: Mapping[str, object], model: str) -> bool:
    return _is_system(message) or _is_dropped_on_send(message, model)


def _json_checked_start(messages: Sequence[AllMessageValues], model: str) -> int:
    trailing: Final = tuple(takewhile(lambda message: _is_system_or_dropped(message, model), reversed(messages)))
    last_sent_offset: Final = 0 if any(_is_system(message) for message in trailing) else 1
    return max(len(messages) - len(trailing) - last_sent_offset, 0)


def _message_mapping(message: AllMessageValues) -> AllMessageValues:
    return (
        cast(AllMessageValues, message.model_dump(exclude_none=True))  # cast-ok: SDK history holds message objects
        if isinstance(message, BaseModel)
        else message
    )


def _is_reasoning_only_assistant_turn(message: Mapping[str, object]) -> bool:
    sanitized: Final = {**message}
    _sanitize_empty_content(sanitized)
    return _is_bare_assistant_message(sanitized)


def _without_trailing_reasoning_only_turns(messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
    """Databricks reads the json_object "json" check off the last message, and a replayed reasoning block has no
    text to carry it, so a reasoning-only assistant turn may not end a json_object request."""
    trailing: Final = sum(1 for _ in takewhile(_is_reasoning_only_assistant_turn, reversed(messages)))
    return messages[: len(messages) - trailing]


def _json_object_ready_messages(
    model: str,
    messages: list[AllMessageValues],  # mutable-ok: inherited transform_request contract
    response_format: object,
    drop_params: bool,
) -> list[AllMessageValues]:  # mutable-ok: inherited transform_request contract
    match response_format:
        case {"type": "json_object"} if "claude" not in model and model.startswith(DATABRICKS_HOSTED_MODEL_PREFIXES):
            sendable: Final = _without_trailing_reasoning_only_turns(tuple(map(_message_mapping, messages)))
            checked_start: Final = _json_checked_start(sendable, model)
            return [
                *sendable[:checked_start],
                *(_json_mode_message(message, drop_params) for message in sendable[checked_start:]),
            ]
        case _:
            return messages


def _is_empty_text_block(block: object) -> bool:
    match block:
        case {"type": "text", "text": str() as text}:
            return not text.strip()
        case {"type": "text", "text": object() as text}:
            return not text
        case {"type": "text"}:
            return True
        case _:
            return False


def _non_string_text_type(block: object) -> str | None:
    match block:
        case {"type": "text", "text": str()}:
            return None
        case {"type": "text", "text": object() as text} if text:
            return type(text).__name__
        case _:
            return None


def _first_non_string_text_type(messages: Sequence[AllMessageValues]) -> str | None:
    blocks: Final = chain.from_iterable(map(_content_blocks, messages))
    return next((type_name for block in blocks if (type_name := _non_string_text_type(block))), None)


def _sanitize_empty_content(message_dict: dict[str, object]) -> None:
    """
    Remove or filter content so empty text blocks are not sent.
    Databricks Model Serving uses Anthropic Messages API spec and rejects empty text blocks.
    """
    content: Final = message_dict.get("content")
    if content is None:
        message_dict.pop("content", None)
        return
    if isinstance(content, str):
        if not content.strip():
            message_dict.pop("content")
        return
    if isinstance(content, list):
        if not content:
            message_dict.pop("content")
            return
        filtered: Final = [
            block for block in _CONTENT_BLOCKS.validate_python(content) if not _is_empty_text_block(block)
        ]
        if not filtered:
            message_dict.pop("content")
        else:
            message_dict["content"] = filtered


def _split_parallel_tool_calls(messages: list[AllMessageValues]) -> list[AllMessageValues]:
    """
    Databricks (OpenAI-compatible serving) rejects a ``tool`` message unless the
    message immediately before it carries ``tool_calls``. A single assistant turn
    with parallel tool calls is followed by one ``tool`` message per call, so every
    result after the first is preceded by another ``tool`` message and 400s. Re-emit
    each result right after an assistant message holding only its matching call:
    ``assistant(tool_calls=[A, B]), tool(A), tool(B)`` becomes
    ``assistant(tool_calls=[A]), tool(A), assistant(tool_calls=[B]), tool(B)``.

    Left untouched (no-op) when the turn is already valid or the history is
    malformed, so no tool call is ever dropped.
    """

    def _expand(
        assistant: ChatCompletionAssistantMessage,
        calls_by_id: dict[str | None, ChatCompletionAssistantToolCall],
        tool_messages: list[ChatCompletionToolMessage],
    ) -> Iterator[AllMessageValues]:
        for position, tool_message in enumerate(tool_messages):
            matched_call = calls_by_id[tool_message["tool_call_id"]]
            if position == 0:
                yield cast(AllMessageValues, {**assistant, "tool_calls": [matched_call]})
            else:
                yield ChatCompletionAssistantMessage(role="assistant", tool_calls=[matched_call])
            yield tool_message

    def _generate() -> Iterator[AllMessageValues]:
        index = 0
        while index < len(messages):
            message = messages[index]
            tool_calls = message.get("tool_calls") if message["role"] == "assistant" else None
            if not tool_calls or len(tool_calls) < 2:
                yield message
                index += 1
                continue
            end = index + 1
            while end < len(messages) and messages[end]["role"] == "tool":
                end += 1
            tool_messages = cast(list[ChatCompletionToolMessage], messages[index + 1 : end])
            calls_by_id = {call["id"]: call for call in tool_calls}
            result_ids = {tool_message["tool_call_id"] for tool_message in tool_messages}
            if len(tool_messages) == len(tool_calls) and set(calls_by_id) == result_ids:
                yield from _expand(cast(ChatCompletionAssistantMessage, message), calls_by_id, tool_messages)
                index = end
            else:
                yield message
                index += 1

    return list(_generate())


if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class _ToolCallFunction(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str | None = None
    arguments: str | None = None


class _StreamedToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = 0
    function: _ToolCallFunction | None = None

    @property
    def function_name(self) -> str | None:
        return None if self.function is None else self.function.name

    @property
    def arguments(self) -> str:
        return "" if self.function is None or self.function.arguments is None else self.function.arguments


_RAW_TOOL_CALLS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_STREAMED_TOOL_CALLS: Final = TypeAdapter(tuple[_StreamedToolCall, ...])
_JSON_TEXT_STARTS: Final = ("{", "[")


def _merged_tool_call_delta(
    fragments: Sequence[tuple[Mapping[str, object], _StreamedToolCall]],
) -> Mapping[str, object]:
    first_delta, first_call = fragments[0]
    if len(fragments) == 1:
        return first_delta
    arguments: Final = "".join(tool_call.arguments for _, tool_call in fragments)
    return {**first_delta, "function": {"name": first_call.function_name, "arguments": arguments}}


def _merged_tool_call_deltas(deltas: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    fragments: Final = tuple(zip(deltas, _STREAMED_TOOL_CALLS.validate_python(deltas), strict=True))
    indexes: Final = tuple(dict.fromkeys(tool_call.index for _, tool_call in fragments))
    return tuple(
        _merged_tool_call_delta(tuple(fragment for fragment in fragments if fragment[1].index == index))
        for index in indexes
    )


def _json_answer_next_to_user_tools(
    tool_calls: Sequence[DatabricksTool] | None, json_mode: bool | None
) -> tuple[str, DatabricksTool] | None:
    if not json_mode or not tool_calls or len(tool_calls) == 1:
        return None
    json_tool_calls: Final = tuple(
        tool_call for tool_call in tool_calls if tool_call["function"]["name"] == RESPONSE_FORMAT_TOOL_NAME
    )
    if len(json_tool_calls) != 1:
        return None
    arguments: Final = _ToolCallFunction.model_validate(json_tool_calls[0]["function"]).arguments
    return None if arguments is None else (arguments, json_tool_calls[0])


class DatabricksConfig(DatabricksBase, OpenAILikeChatConfig, AnthropicConfig):
    """
    Reference: https://docs.databricks.com/en/machine-learning/foundation-models/api-reference.html#chat-request
    """

    max_tokens: int | None = None
    temperature: int | None = None
    top_p: int | None = None
    top_k: int | None = None
    stop: list[str] | str | None = None
    n: int | None = None

    def __init__(
        self,
        max_tokens: int | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        top_k: int | None = None,
        stop: list[str] | str | None = None,
        n: int | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @property
    def custom_llm_provider(self) -> str | None:
        return "databricks"

    @classmethod
    def get_config(
        cls,
        *,
        model: str | None = None,
        configured_max_output_tokens: int | None = None,
        custom_llm_provider: str | None = None,
    ):
        return super().get_config()

    def get_json_schema_from_pydantic_object(
        self,
        response_format: (  # mutable-ok: matches BaseConfig override signature
            type[BaseModel] | dict[str, object] | None
        ),
    ) -> dict[str, object] | None:  # mutable-ok: BaseConfig contract returns a dict
        return _RESPONSE_FORMAT_ADAPTER.validate_python(type_to_response_format_param(response_format=response_format))

    def get_required_params(self) -> list[ProviderField]:
        """For a given provider, return it's required fields with a description"""
        return [
            ProviderField(
                field_name="api_key",
                field_type="string",
                field_description="Your Databricks API Key.",
                field_value="dapi...",
            ),
            ProviderField(
                field_name="api_base",
                field_type="string",
                field_description="Your Databricks API Base.",
                field_value="https://adb-..",
            ),
        ]

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        # Check for custom user agent in optional_params or environment
        # This allows partners building on LiteLLM to set their own telemetry
        # Use pop() to remove these keys so they don't get sent to the API
        custom_user_agent: Final = (
            optional_params.pop("user_agent", None)
            or optional_params.pop("databricks_user_agent", None)
            or litellm_params.get("user_agent")
            or os.getenv("LITELLM_USER_AGENT")
            or os.getenv("DATABRICKS_USER_AGENT")
        )

        api_base, headers = self.databricks_validate_environment(
            api_base=api_base,
            api_key=api_key,
            endpoint_type="chat_completions",
            custom_endpoint=False,
            headers=headers,
            custom_user_agent=custom_user_agent,
        )
        # Ensure Content-Type header is set
        headers["Content-Type"] = "application/json"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        use_ai_gateway: Final = self.uses_ai_gateway(model)
        return join_api_base(self._get_api_base(api_base, use_ai_gateway=use_ai_gateway), "chat/completions")

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        return extra_body

    def merge_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: the merged body is the dict the HTTP handler signs and sends
        return {**request, **extra_body}

    def get_supported_openai_params(self, model: str | None = None) -> list[str]:
        return [
            "stream",
            "stop",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "n",
            "response_format",
            "tools",
            "tool_choice",
            "reasoning_effort",
            "thinking",
            "service_tier",
            *(("logprobs", "top_logprobs") if model is None or _serves_logprobs(model) else ()),
        ]

    @staticmethod
    def _uses_anthropic_thinking_param(model: str) -> bool:
        from litellm.utils import supports_anthropic_thinking_payload

        normalized: Final = model.lower().replace(".", "-")
        return "claude" in normalized or supports_anthropic_thinking_payload(
            model=normalized, custom_llm_provider="databricks"
        )

    def convert_anthropic_tool_to_databricks_tool(self, tool: AllAnthropicToolsValues | None) -> DatabricksTool | None:
        if tool is None:
            return None

        # Build DatabricksFunction explicitly to avoid parameter conflicts
        function_params: Final[DatabricksFunction] = {
            "name": tool["name"],
            "parameters": cast(dict, tool.get("input_schema") or {}),
        }

        # Only add description if it exists
        description: Final = tool.get("description")
        if description is not None:
            function_params["description"] = cast(dict | str, description)

        return DatabricksTool(
            type="function",
            function=function_params,
        )

    def _map_openai_to_dbrx_tool(self, model: str, tools: list, drop_params: bool) -> list[DatabricksTool]:
        # if not claude, send as is
        if "claude" not in model:
            return tools

        # if claude, convert to anthropic tool and then to databricks tool
        anthropic_tools, _ = self._map_tools(
            tools=list(
                tools_without_unsupported_tool_search(
                    tools=_TOOLS_ADAPTER.validate_python(tools),
                    model=model,
                    route="databricks",
                    drop_params=drop_params,
                    remedy="",
                )
            )
        )  # unclear how mcp tool calling on databricks works
        databricks_tools: Final = [
            cast(DatabricksTool, self.convert_anthropic_tool_to_databricks_tool(tool)) for tool in anthropic_tools
        ]
        return databricks_tools

    def map_response_format_to_databricks_tool(
        self,
        model: str,
        value: dict[str, object] | None,
        optional_params: dict,
        tool_is_forced: bool,
    ) -> DatabricksTool | None:
        if value is None:
            return None

        tool: Final = self.map_response_format_to_anthropic_tool(value, optional_params, tool_is_forced)

        databricks_tool: Final = self.convert_anthropic_tool_to_databricks_tool(tool)
        return databricks_tool

    def remove_cache_control_flag_from_messages_and_tools(
        self,
        model: str,  # allows overrides to selectively run this
        messages: list[AllMessageValues],
        tools: list["ChatCompletionToolParam"] | None = None,
    ) -> tuple[list[AllMessageValues], list["ChatCompletionToolParam"] | None]:
        """
        Override the parent class method to preserve cache_control for models on Databricks.
        Databricks supports Anthropic-style cache control for Claude models.
        Databricks ignores the cache_control flag with other models.
        """
        # TODO: Think about how to best design the request transformation so that
        # every request doesn't have to be transformed for to OpenAI and Anthropic request formats.
        return messages, tools

    def translates_prompt_cache_breakpoint_to_cache_control(
        self, model: str, litellm_params: Mapping[str, object]
    ) -> bool:
        return names_claude(model, litellm_params)

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops" if "claude" in model else "forwards"

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
        replace_max_completion_tokens_with_max_tokens: bool = True,
    ) -> dict[str, object]:
        request_params: Final = tool_params_without_hosted_mcp(
            non_default_params,
            model=model,
            route="databricks",
            drop_params=drop_params,
            handling=self.hosted_mcp_tool_handling(model),
        )
        mapped_params: Final = super().map_openai_params(
            dict(_without_text_completion_logprobs(request_params, model, drop_params)),
            optional_params,
            model,
            drop_params,
        )
        if "claude" in model:
            AnthropicConfig.map_disabled_thinking(
                model=model, optional_params=mapped_params, custom_llm_provider="databricks"
            )
            AnthropicConfig.translate_legacy_thinking_for_adaptive_model(
                model=model, optional_params=mapped_params, custom_llm_provider="databricks", drop_params=drop_params
            )
        if "tools" in mapped_params:
            mapped_params["tools"] = self._map_openai_to_dbrx_tool(
                model=model, tools=mapped_params["tools"], drop_params=drop_params
            )
        if "max_completion_tokens" in request_params and replace_max_completion_tokens_with_max_tokens:
            mapped_params["max_tokens"] = request_params[
                "max_completion_tokens"
            ]  # most openai-compatible providers support 'max_tokens' not 'max_completion_tokens'
            mapped_params.pop("max_completion_tokens", None)

        if "response_format" in request_params and "claude" in model:
            tool_is_forced: Final = AnthropicConfig.response_format_tool_can_be_forced(
                model, "databricks", REQUEST_PARAMS.validate_python(request_params)
            )
            _tool: Final = self.map_response_format_to_databricks_tool(
                model,
                request_params["response_format"],
                mapped_params,
                tool_is_forced,
            )

            if _tool is not None:
                self._add_tools_to_optional_params(optional_params=optional_params, tools=[_tool])
                optional_params["json_mode"] = True
                if tool_is_forced:
                    _tool_choice: Final = ChatCompletionToolChoiceObjectParam(
                        type="function",
                        function=ChatCompletionToolChoiceFunctionParam(name=RESPONSE_FORMAT_TOOL_NAME),
                    )
                    optional_params["tool_choice"] = _tool_choice
            optional_params.pop(
                "response_format", None
            )  # unsupported for claude models - if json_schema -> convert to tool call

        if "reasoning_effort" in request_params and self._uses_anthropic_thinking_param(model):
            reasoning_effort_value: Final = request_params.get("reasoning_effort")
            mapped_thinking: Final = AnthropicConfig._map_reasoning_effort(
                reasoning_effort=reasoning_effort_value,
                model=model,
                custom_llm_provider="databricks",
                llm_provider="databricks",
                drop_params=drop_params,
            )
            if mapped_thinking is None or mapped_thinking.get("type") in ("disabled", "between_tools"):
                optional_params.pop("thinking", None)
                optional_params.pop("output_config", None)
            if mapped_thinking is not None:
                optional_params["thinking"] = mapped_thinking
                if mapped_thinking.get("type") not in (
                    "disabled",
                    "between_tools",
                ) and AnthropicConfig._is_adaptive_thinking_model(model, "databricks"):
                    mapped_effort: str | None = None
                    if isinstance(reasoning_effort_value, str):
                        mapped_effort = REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT.get(reasoning_effort_value)
                    if mapped_effort is None:
                        AnthropicConfig._raise_invalid_reasoning_effort(
                            model=model,
                            value=reasoning_effort_value,
                            llm_provider="databricks",
                        )
                    optional_params["output_config"] = {"effort": mapped_effort}
            optional_params.pop("reasoning_effort", None)
        ## handle thinking tokens
        self.update_optional_params_with_thinking_tokens(
            non_default_params=request_params, optional_params=mapped_params
        )
        gated_thinking: Final = strip_beta_gated_thinking(
            mapped_params.get("thinking"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # mapped_params is the base config's bare dict
            frozenset(),
            drop_params=drop_params,
        )
        if gated_thinking.stripped:
            log_beta_gated_strips(gated_thinking.stripped, model=model, provider="databricks")
            mapped_params["thinking"] = gated_thinking.thinking

        return mapped_params

    def _should_fake_stream(self, optional_params: Mapping[str, object]) -> bool:
        """
        Databricks doesn't support 'response_format' while streaming
        """
        if optional_params.get("response_format") is not None:
            return True

        return False

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: inherited contract
        optional_params: dict[str, object],  # mutable-ok: inherited contract
        litellm_params: dict[str, object],  # mutable-ok: inherited contract
        headers: dict[str, object],  # mutable-ok: inherited contract
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        match _first_non_string_text_type(messages):
            case str() as type_name:
                raise DatabricksException(
                    status_code=400,
                    message=f"A text content block needs a string 'text', got {type_name}",
                )
            case None:
                pass
        return super().transform_request(
            model=model,
            messages=_json_object_ready_messages(
                model,
                messages,
                optional_params.get("response_format"),
                drop_params=drops_unsupported_params(litellm_params.get("drop_params")),
            ),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    @overload
    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...

    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: bool = False
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        """
        Databricks does not support:
        - 'name' in user message.
        - the `prefix` prefill flag Mistral and DeepSeek read, which Claude does not need to continue an assistant turn.
        - non-Claude json_object "json" checks read only string content, so a single text block is sent as a string.
        - empty or missing `function.arguments` on replayed `tool_calls`, which must be a valid JSON string (`"{}"`).

        Hosted FMAPI reasoning models replay prior assistant reasoning as a public `reasoning` content block.
        Claude, Gemini, and OpenAI partner models 400 on unsigned replayed reasoning and text-only models 400 on
        any non-text content part, so it stays stripped for them and for models not known to reason.
        """
        new_messages = []
        for idx, message in enumerate(messages):
            if isinstance(message, BaseModel):
                _message = message.model_dump(exclude_none=True)
            else:
                _message = message
            _message = strip_name_from_message(_message, allowed_name_roles=["user"])
            # Move message-level cache_control into a content block when content is a string.
            if "cache_control" in _message and isinstance(_message.get("content"), str):
                _message = self._move_cache_control_into_string_content_block(_message)
            # Replay reasoning before it is stripped, while the internal fields are still readable.
            if _message["role"] == "assistant" and _should_replay_reasoning_as_content_block(model):
                _message = cast(  # cast-ok: injection returns a copy of the same message shape
                    AllMessageValues, _inject_reasoning_content_block(_message)
                )
            _message = strip_prefill_prefix_field(strip_litellm_internal_message_fields(_message))
            _sanitize_empty_content(cast(dict[str, object], _message))
            if _is_bare_assistant_message(_message):
                continue
            new_messages.append(
                _normalize_empty_tool_call_arguments(
                    _collapse_single_text_block(_message) if "claude" not in model else _message
                )
            )

        if "claude" not in model:
            new_messages = _split_parallel_tool_calls(
                merge_consecutive_system_messages(cast(list[AllMessageValues], new_messages))
            )

        if is_async:
            return super()._transform_messages(messages=new_messages, model=model, is_async=cast(Literal[True], True))
        else:
            return super()._transform_messages(messages=new_messages, model=model, is_async=cast(Literal[False], False))

    def _move_cache_control_into_string_content_block(self, message: AllMessageValues) -> AllMessageValues:
        """
        Moves message-level cache_control into a content block when content is a string.

        Transforms:
            {"role": "user", "content": "text", "cache_control": {...}}
        Into:
            {"role": "user", "content": [{"type": "text", "text": "text", "cache_control": {...}}]}

        This is required for Anthropic's prompt caching API when cache_control is specified
        at the message level but content is a simple string (not already an array of content blocks).
        """
        content: Final = message.get("content")
        # Create new message with cache_control moved into content block
        transformed_message: Final = cast(dict[str, object], message.copy())
        cache_control: Final = transformed_message.pop("cache_control")
        transformed_message["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": cache_control,
            }
        ]
        return cast(AllMessageValues, transformed_message)

    @staticmethod
    def extract_content_str(
        content: AllDatabricksContentValues | None,
    ) -> str | None:
        if content is None:
            return None
        if isinstance(content, str):
            return content
        elif isinstance(content, list):
            content_str = ""
            for item in content:
                if item.get("type") == "text":
                    text_value = item.get("text", "")
                    content_str += str(text_value) if text_value is not None else ""
            return content_str
        else:
            raise Exception(f"Unsupported content type: {type(content)}")

    @staticmethod
    def extract_reasoning_content(
        content: AllDatabricksContentValues | None,
    ) -> tuple[
        str | None,
        list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
    ]:
        """
        Extract and return the reasoning content and thinking blocks
        """
        if content is None:
            return None, None
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None
        reasoning_content: str | None = None
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "reasoning":
                    summary_list = item.get("summary", [])
                    if isinstance(summary_list, list):
                        for sum in summary_list:
                            if reasoning_content is None:
                                reasoning_content = ""
                            reasoning_content += sum["text"]
                            thinking_block = ChatCompletionThinkingBlock(
                                type="thinking",
                                thinking=sum.get("text", ""),
                                signature=sum.get("signature", ""),
                            )
                            if thinking_blocks is None:
                                thinking_blocks = []
                            thinking_blocks.append(thinking_block)
        return reasoning_content, thinking_blocks

    @staticmethod
    def extract_top_level_reasoning_content(delta: DatabricksDelta) -> str | None:
        return delta.get("reasoning_content")

    @staticmethod
    def resolve_reasoning_and_content(
        message: DatabricksMessage, block_reasoning_content: str | None
    ) -> tuple[str | None, str | None]:
        content_str: Final = DatabricksConfig.extract_content_str(message.get("content"))
        if block_reasoning_content is not None:
            return block_reasoning_content, content_str
        return extract_reasoning_content({**message, "content": content_str})

    @staticmethod
    def extract_citations(
        content: AllDatabricksContentValues | None,
    ) -> Sequence[Sequence[Mapping[str, object]]] | None:
        if content is None:
            return None
        citations: Final[list[Sequence[Mapping[str, object]]]] = []
        if isinstance(content, list):
            for item in content:
                text = item.get("text", None)
                if citations_item := item.get("citations"):
                    citations.append([{**citation, "supported_text": text} for citation in citations_item])
        return citations or None

    @staticmethod
    def extract_images(
        content: AllDatabricksContentValues | None, first_index: int = 0
    ) -> tuple[ImageURLListItem, ...]:
        if not isinstance(content, list):
            return ()
        urls: Final = tuple(
            url
            for item in content
            if "image_url" in item
            and item["type"] == "image_url"
            and item["image_url"]
            and (url := item["image_url"].get("url"))
            and url.startswith("data:image/")
        )
        return tuple(
            ImageURLListItem(image_url={"url": url}, index=first_index + offset, type="image_url")
            for offset, url in enumerate(urls)
        )

    def _transform_dbrx_choices(self, choices: list[DatabricksChoice], json_mode: bool | None = None) -> list[Choices]:
        transformed_choices: Final[list[Choices]] = []

        for choice in choices:
            ## HANDLE JSON MODE - anthropic returns single function call]
            tool_calls = choice["message"].get("tool_calls", None)
            if tool_calls is not None:
                _openai_tool_calls = []
                for _tc in tool_calls:
                    _openai_tc = ChatCompletionMessageToolCall(**_tc)
                    _openai_tool_calls.append(_openai_tc)
                fixed_tool_calls = handle_invalid_parallel_tool_calls(_openai_tool_calls)

                if fixed_tool_calls is not None:
                    tool_calls = fixed_tool_calls

            translated_message: Message | None = None
            finish_reason: str | None = None
            if tool_calls and should_convert_tool_call_to_json_mode(
                tool_calls=tool_calls,
                convert_tool_call_to_json_mode=json_mode,
            ):
                # to support response_format on claude models
                json_mode_content_str: str | None = str(tool_calls[0]["function"].get("arguments", "")) or None
                if json_mode_content_str is not None:
                    translated_message = Message(content=json_mode_content_str)
                    finish_reason = "stop"

            if translated_message is None:
                (
                    block_reasoning_content,
                    thinking_blocks,
                ) = DatabricksConfig.extract_reasoning_content(choice["message"].get("content"))
                reasoning_content, content_str = DatabricksConfig.resolve_reasoning_and_content(
                    choice["message"], block_reasoning_content
                )

                citations = DatabricksConfig.extract_citations(choice["message"].get("content"))
                message_tool_calls = choice["message"].get("tool_calls")
                json_answer = _json_answer_next_to_user_tools(message_tool_calls, json_mode)

                translated_message = Message(
                    role="assistant",
                    content=content_str if json_answer is None else json_answer[0],
                    images=list(DatabricksConfig.extract_images(choice["message"].get("content"))) or None,
                    reasoning_content=reasoning_content,
                    thinking_blocks=thinking_blocks,
                    tool_calls=(
                        message_tool_calls
                        if json_answer is None or message_tool_calls is None
                        else [tool_call for tool_call in message_tool_calls if tool_call is not json_answer[1]]
                    ),
                    provider_specific_fields=({"citations": citations} if citations is not None else None),
                )

            if finish_reason is None:
                finish_reason = choice["finish_reason"]

            translated_choice = Choices(
                finish_reason=finish_reason,
                index=choice["index"],
                message=translated_message,
                logprobs=choice.get("logprobs"),
                enhancements=None,
            )

            transformed_choices.append(translated_choice)

        return transformed_choices

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        # Redact sensitive data before logging to prevent credential leakage
        redacted_request_data: Final = self.redact_sensitive_data(request_data)

        ## LOGGING - Never log actual API keys
        logging_obj.post_call(
            input=messages,
            api_key="[REDACTED]",
            original_response=raw_response.text,
            additional_args={"complete_input_dict": redacted_request_data},
        )

        ## RESPONSE OBJECT
        try:
            decoded_response: Final[DatabricksResponse] = raw_response.json()
            completion_response: Final = DatabricksResponse(**decoded_response)
        except Exception as e:
            response_headers: Final = getattr(raw_response, "headers", None)
            raise DatabricksException(
                message=f"Unable to get json response - {e}, Original Response: {raw_response.text}",
                status_code=raw_response.status_code,
                headers=response_headers,
            )

        _custom_llm_provider: Final = litellm_params.get("custom_llm_provider") or "databricks"
        _response_model: Final = completion_response.get("model") or ""
        model_response.model = f"{_custom_llm_provider}/{_response_model}"
        set_hidden_param(model_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, f"{_custom_llm_provider}/")
        model_response.id = completion_response.get("id") or model_response.id
        model_response.created = completion_response["created"]
        if "system_fingerprint" in completion_response:
            model_response.system_fingerprint = (  # rebind-ok: fills the caller's model_response like id above
                completion_response["system_fingerprint"]
            )
        setattr(model_response, "usage", Usage(**completion_response["usage"]))
        served_tier: Final = completion_response.get("service_tier")
        if isinstance(served_tier, str) and served_tier:
            setattr(model_response, "service_tier", served_tier)  # noqa: B010  # no declared field

        model_response.choices = self._transform_dbrx_choices(
            choices=completion_response["choices"],
            json_mode=json_mode,
        )

        return model_response

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        return DatabricksChatResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> "DatabricksChatResponseIterator":
        return self.get_model_response_iterator(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_base=self.resolve_api_base(target.api_base),
            api_key=self.resolve_api_key(target.api_key),
            headers=target.headers or litellm.headers,
        )


class DatabricksChatResponseIterator(BaseModelResponseIterator):
    def __init__(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        super().__init__(streaming_response, sync_stream)

        self.json_mode = json_mode
        self._json_tool_indexes: frozenset[int] = frozenset()
        self._called_user_tool = False
        self._held_text = ""
        self._held_tool_calls: tuple[Mapping[str, object], ...] = ()
        self._streams_text = False
        self._streamed_image_counts: Mapping[int, int] = MappingProxyType({})

    def _record_tool_call_names(self, tool_calls: Sequence[_StreamedToolCall]) -> None:
        named: Final = tuple((tool_call.index, tool_call.function_name) for tool_call in tool_calls)
        self._json_tool_indexes = self._json_tool_indexes | frozenset(
            index for index, name in named if name == RESPONSE_FORMAT_TOOL_NAME
        )
        self._called_user_tool = self._called_user_tool or any(
            name is not None and name != RESPONSE_FORMAT_TOOL_NAME for _, name in named
        )

    def _renumbered_user_tool_delta(
        self, raw_tool_call: Mapping[str, object], tool_call: _StreamedToolCall
    ) -> Mapping[str, object]:
        json_tools_before: Final = sum(1 for json_index in self._json_tool_indexes if json_index < tool_call.index)
        return {**raw_tool_call, "index": tool_call.index - json_tools_before}

    def _split_json_mode_tool_calls(
        self, raw_tool_calls: Sequence[Mapping[str, object]]
    ) -> tuple[str | None, tuple[Mapping[str, object], ...] | None]:
        tool_calls: Final = _STREAMED_TOOL_CALLS.validate_python(raw_tool_calls)
        self._record_tool_call_names(tool_calls)
        json_deltas: Final = tuple(tool_call for tool_call in tool_calls if tool_call.index in self._json_tool_indexes)
        user_deltas: Final = tuple(
            self._renumbered_user_tool_delta(raw_tool_call, tool_call)
            for raw_tool_call, tool_call in zip(raw_tool_calls, tool_calls, strict=True)
            if tool_call.index not in self._json_tool_indexes
        )
        json_arguments: Final = "".join(tool_call.arguments for tool_call in json_deltas) if json_deltas else None
        return json_arguments, user_deltas or None

    def _json_mode_delta(
        self,
        text: str | None,
        json_arguments: str | None,
        user_tool_calls: tuple[Mapping[str, object], ...] | None,
        finishes: bool,
    ) -> tuple[str | None, tuple[Mapping[str, object], ...] | None]:
        if self._streams_text:
            return text, user_tool_calls
        pending: Final = self._held_text + (text or "")
        tool_calls: Final = self._held_tool_calls + (user_tool_calls or ())
        if self._json_tool_indexes:
            self._held_text, self._held_tool_calls = "", ()
            return json_arguments, _merged_tool_call_deltas(tool_calls) or None
        if finishes or pending.lstrip().startswith(_JSON_TEXT_STARTS):
            self._held_text, self._held_tool_calls, self._streams_text = "", (), True
            return pending or None, _merged_tool_call_deltas(tool_calls) or None
        if pending:
            self._held_text, self._held_tool_calls = pending, tool_calls
            return None, None
        return None, user_tool_calls

    def _split_delta_content(
        self, content: AllDatabricksContentValues | None, choice_index: object
    ) -> tuple[
        str | None,
        str | None,
        Sequence[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
        tuple[ImageURLListItem, ...],
    ]:
        index: Final = choice_index if isinstance(choice_index, int) else 0
        images_so_far: Final = self._streamed_image_counts.get(index, 0)
        images: Final = DatabricksConfig.extract_images(content, first_index=images_so_far)
        self._streamed_image_counts = MappingProxyType(
            {**self._streamed_image_counts, index: images_so_far + len(images)}
        )
        return (
            DatabricksConfig.extract_content_str(content),
            *DatabricksConfig.extract_reasoning_content(content),
            images,
        )

    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        try:
            translated_choices: Final = []
            for choice in chunk["choices"]:
                tool_calls = choice["delta"].get("tool_calls")
                json_arguments, json_mode_tool_calls = (
                    self._split_json_mode_tool_calls(_RAW_TOOL_CALLS.validate_python(tool_calls))
                    if tool_calls and self.json_mode
                    else (None, None)
                )
                if tool_calls and not self.json_mode:
                    for _tc in tool_calls:
                        if _tc.get("function", {}).get("arguments") == "{}":
                            _tc["function"]["arguments"] = ""  # avoid invalid json
                if isinstance(choice["delta"].get("content"), list) and (content := choice["delta"]["content"]):
                    if citations := content[0].get("citations"):
                        # TODO: Databricks delta does not include supported text or chunk type.
                        # Add either here once Databricks supports it to enable citation linkage.
                        choice["delta"].setdefault("provider_specific_fields", {})["citation"] = citations[
                            0
                        ]  # Databricks Content item always has citation as a list of list
                content_str, block_reasoning_content, thinking_blocks, images = self._split_delta_content(
                    choice["delta"].get("content"), choice.get("index")
                )
                if self.json_mode:
                    choice["delta"]["content"], choice["delta"]["tool_calls"] = self._json_mode_delta(
                        content_str, json_arguments, json_mode_tool_calls, choice.get("finish_reason") is not None
                    )
                else:
                    choice["delta"]["content"] = content_str
                if images:
                    choice["delta"]["images"] = list(images)
                choice["delta"]["reasoning_content"] = (
                    block_reasoning_content
                    if block_reasoning_content is not None
                    else DatabricksConfig.extract_top_level_reasoning_content(choice["delta"])
                )
                choice["delta"]["thinking_blocks"] = (
                    [{**block, "index": position} for position, block in enumerate(thinking_blocks)]
                    if thinking_blocks
                    else thinking_blocks
                )
                if (
                    len(self._json_tool_indexes) == 1
                    and not self._called_user_tool
                    and choice.get("finish_reason") == "tool_calls"
                ):
                    choice["finish_reason"] = "stop"
                translated_choices.append(choice)
            service_tier: Final = chunk.get("service_tier")
            if isinstance(service_tier, str) and service_tier:
                return ModelResponseStream(
                    id=chunk["id"],
                    object="chat.completion.chunk",
                    created=chunk["created"],
                    model=chunk["model"],
                    choices=translated_choices,
                    usage=chunk.get("usage"),
                    service_tier=service_tier,
                )
            return ModelResponseStream(
                id=chunk["id"],
                object="chat.completion.chunk",
                created=chunk["created"],
                model=chunk["model"],
                choices=translated_choices,
                usage=chunk.get("usage"),
            )
        except KeyError as e:
            raise DatabricksException(
                message=f"KeyError: {e}, Got unexpected response from Databricks: {chunk}",
                status_code=400,
            )
        except Exception as e:
            raise e
