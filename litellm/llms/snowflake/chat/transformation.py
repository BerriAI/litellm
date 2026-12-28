"""
Snowflake Cortex REST API — Chat Transformation

Routes to native Cortex REST API endpoints based on model:
  - Claude models → POST /api/v2/cortex/v1/messages (Anthropic format)
  - All other models → POST /api/v2/cortex/v1/chat/completions (OpenAI format)

Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api
"""

import copy
import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Protocol, TypedDict
from urllib.parse import urlsplit, urlunsplit

import httpx
from typing_extensions import ReadOnly

import litellm
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, iter_items
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.model_cost_table import published
from litellm.litellm_core_utils.prompt_templates.common_utils import with_forwarded_text_offsets, without_text_offsets
from litellm.litellm_core_utils.prompt_templates.factory import (
    anthropic_process_openai_file_message,
    assistant_content_in_written_order,
    convert_to_anthropic_tool_result,
    create_anthropic_image_param,
    select_anthropic_content_block_type_for_file,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import async_inline_remote_media
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicStreamParser
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import normalize_cache_control_in_anthropic_payload
from litellm.llms.openai.chat.gpt_reasoning_transformation import (
    OpenAIGPT5Config,
    get_effort_level,
    unsupported_reasoning_effort_message,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionToolCallChunk,
    ChatCompletionToolMessage,
    ChatCompletionUsageBlock,
)
from litellm.types.utils import (
    Choices,
    GenericStreamingChunk,
    Message,
    ModelResponse,
    ModelResponseStream,
)

from ...base_llm.base_model_iterator import BaseModelResponseIterator
from ...openai_like.chat.transformation import OpenAIGPTConfig
from ..utils import SnowflakeBaseConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

ANTHROPIC_VERSION: Final = "2023-06-01"

_CLAUDE_MODEL_PREFIXES: Final = (
    "claude-",
    "claude_",
)

_CORTEX_MESSAGES_ROUTE: Final = "cortex/v1/messages"
_CORTEX_CHAT_COMPLETIONS_ROUTE: Final = "cortex/v1/chat/completions"
_CORTEX_ENDPOINT_SUFFIXES: Final = (
    f"/{_CORTEX_MESSAGES_ROUTE}",
    f"/{_CORTEX_CHAT_COMPLETIONS_ROUTE}",
)

# Ref: "Detailed compatibility chart" in the Cortex REST API docs. Cortex ignores these for every other family.
_OPENAI_MODEL_PARAMS: Final = ("response_format", "parallel_tool_calls")
# OpenAI rejects these on its reasoning models, so they are only offered for the others.
_OPENAI_NON_REASONING_MODEL_PARAMS: Final = ("stop", "frequency_penalty", "presence_penalty", "logit_bias")


class _AnthropicContentBlock(TypedDict, total=False):
    type: ReadOnly[str]
    text: ReadOnly[str]
    id: ReadOnly[str]
    name: ReadOnly[str]
    input: ReadOnly[Mapping[str, object]]


class _AnthropicUsageBlock(TypedDict, total=False):
    input_tokens: ReadOnly[int]
    output_tokens: ReadOnly[int]


class _AnthropicMessagesResponse(TypedDict, total=False):
    id: ReadOnly[str]
    model: ReadOnly[str]
    stop_reason: ReadOnly[str]
    content: ReadOnly[Sequence[_AnthropicContentBlock]]
    usage: ReadOnly[_AnthropicUsageBlock]


class _ChatCompletionsResponse(Protocol):
    """Response view that decodes the Cortex chat-completions body as a field mapping."""

    def json(self) -> Mapping[str, object]: ...


class _MessagesResponse(Protocol):
    """Response view that decodes the Cortex messages body in Anthropic shape."""

    def json(self) -> _AnthropicMessagesResponse: ...


def _decoded_chat_completions(response: _ChatCompletionsResponse) -> Mapping[str, object]:
    return response.json()


def _decoded_messages(response: _MessagesResponse) -> _AnthropicMessagesResponse:
    return response.json()


def is_snowflake_claude_model(model: str) -> bool:
    """Return True if model name (after stripping snowflake/ prefix) is a Claude model."""
    name: Final = model.lower().removeprefix("snowflake/")
    return any(name.startswith(p) for p in _CLAUDE_MODEL_PREFIXES)


def _is_openai_reasoning_model(name: str) -> bool:
    """Without a cost map flag only GPT-4 and gpt-5-chat are non-reasoning, so an unlisted model gets OpenAI's current behavior."""
    row: Final = as_str_mapping(published().get(f"snowflake/{name}")) or {}
    flag: Final = row.get("supports_reasoning")
    return flag if isinstance(flag, bool) else not name.startswith(("openai-gpt-4", "openai-gpt-5-chat"))


def _with_accepted_reasoning_effort(
    params: Mapping[str, object], model: str, drop_params: bool
) -> Mapping[str, object]:
    effort: Final = get_effort_level(params.get("reasoning_effort"))
    if effort is None:
        return params
    others: Final = {param: value for param, value in params.items() if param != "reasoning_effort"}
    if not OpenAIGPT5Config.refuses_reasoning_effort_level(
        f"snowflake/{model.lower().removeprefix('snowflake/')}", effort
    ):
        return {**others, "reasoning_effort": effort}
    if drop_params:
        return others
    raise UnsupportedParamsError(
        message=unsupported_reasoning_effort_message("reasoning_effort", effort, model),
        llm_provider="snowflake",
        model=model,
        status_code=400,
    )


def _rewrite_full_cortex_endpoint_url(api_base: str, route: str) -> str | None:
    parts: Final = urlsplit(api_base)
    normalized_path: Final = parts.path.rstrip("/")
    matched_suffix: Final = next(
        (suffix for suffix in _CORTEX_ENDPOINT_SUFFIXES if normalized_path.endswith(suffix)),
        None,
    )
    if matched_suffix is None:
        return None
    base_path: Final = normalized_path.removesuffix(matched_suffix).rstrip("/")
    rewritten_path: Final = f"{base_path}/{route}"
    return urlunsplit((parts.scheme, parts.netloc, rewritten_path, parts.query, parts.fragment))


def _convert_image_url_to_anthropic(block: Mapping[str, object]) -> object:
    """One OpenAI ``image_url`` block in the native shape Cortex accepts.

    Cortex documents base64 sources only, so remote URLs are inlined the way every
    other base64-only Anthropic dialect (Bedrock invoke, Vertex) inlines them, and
    pdf/text data URIs become document blocks rather than malformed image blocks.
    """
    image_url: Final = block.get("image_url")
    url: Final = image_url if isinstance(image_url, str) else _str_field(image_url, "url")
    if not url:
        return block

    converted: Final = (
        anthropic_process_openai_file_message({"type": "file", "file": {"file_data": url}})
        if select_anthropic_content_block_type_for_file(_data_uri_media_type(url)) == "document"
        else create_anthropic_image_param(
            image_url if isinstance(image_url, dict) else url,
            format=_str_field(image_url, "format"),
            is_bedrock_invoke=True,
        )
    )
    return _with_cache_control(converted, block)


def _convert_file_to_anthropic(block: Mapping[str, object]) -> object:
    file_data: Final = _str_field(block.get("file"), "file_data")
    if not file_data:
        return block
    return _with_cache_control(
        anthropic_process_openai_file_message({"type": "file", "file": {"file_data": file_data}}), block
    )


def _with_cache_control(converted: Mapping[str, object], block: Mapping[str, object]) -> Mapping[str, object]:
    cache_control: Final = block.get("cache_control")
    if cache_control is None:
        return converted
    return {**converted, "cache_control": cache_control}


def _str_field(container: object, key: str) -> str | None:
    value: Final = container.get(key) if isinstance(container, dict) else None
    return value if isinstance(value, str) else None


def _data_uri_media_type(url: str) -> str:
    match: Final = re.match(r"data:([^;,]+)", url)
    return match.group(1) if match else ""


def _convert_media_block_to_anthropic(block: object) -> object:
    mapping: Final = as_str_mapping(block)
    if mapping is None:
        return block
    match mapping.get("type"):
        case "image_url":
            return _convert_image_url_to_anthropic(mapping)
        case "file":
            return _convert_file_to_anthropic(mapping)
        case _:
            return block


def _convert_media_blocks_to_anthropic(content: object) -> object:
    if not isinstance(content, list):
        return content
    return [_convert_media_block_to_anthropic(block) for block in content]


def _convert_tool_result_to_anthropic(
    content: object, tool_call_id: str, cache_control: object
) -> Mapping[str, object]:
    """The Anthropic ``tool_result`` block for one OpenAI tool message.

    Delegating to the shared converter keeps image, document and per-block cache
    breakpoints identical to every other Anthropic dialect; only the plain-string
    and non-list shapes it does not model are handled here.
    """
    if not isinstance(content, list):
        plain: Final[dict[str, object]] = {  # mutable-ok: JSON wire block
            "type": "tool_result",
            "tool_use_id": tool_call_id,
            "content": content if isinstance(content, str) else json.dumps(content),
        }
        return {**plain, "cache_control": cache_control} if cache_control is not None else plain
    converted: Final = convert_to_anthropic_tool_result(
        ChatCompletionToolMessage(role="tool", tool_call_id=tool_call_id, content=content),
        force_base64=True,
    )
    if cache_control is None:
        return converted
    return {**converted, "cache_control": cache_control}


def _replayable_thinking_blocks(msg: object) -> tuple[Mapping[str, object], ...]:
    """The assistant turn's thinking blocks that can legally be echoed back.

    Only signed blocks round-trip: Cortex rejects a thinking block whose signature is
    missing, which is what an unsigned block from a non-thinking turn would produce.
    """
    fields: Final = as_str_mapping(msg) or {
        name: getattr(msg, name, None) for name in ("thinking_blocks", "provider_specific_fields")
    }
    blocks: Final = with_forwarded_text_offsets(fields, fields.get("thinking_blocks"))
    if not isinstance(blocks, list):
        return ()
    mappings: Final = tuple(filter(None, map(as_str_mapping, blocks)))
    return tuple(block for block in mappings if block.get("signature") or block.get("type") == "redacted_thinking")


def _signed_thinking_blocks(msg: object) -> list[dict[str, object]]:  # mutable-ok: JSON wire blocks
    return [
        {key: value for key, value in block.items() if key not in ("index", "text_offset")}
        for block in _replayable_thinking_blocks(msg)
    ]


def _thinking_and_text_in_written_order(
    msg: object, content: object
) -> list[dict[str, object]] | None:  # mutable-ok: JSON wire blocks
    written: Final = assistant_content_in_written_order(
        {"content": content, "thinking_blocks": _replayable_thinking_blocks(msg)}
    )
    return None if written is None else [dict(part) for part in written]


def _clean_input_schema(schema: object) -> object:
    return {key: value for key, value in schema.items() if key != "$schema"} if isinstance(schema, Mapping) else schema


class SnowflakeConfig(SnowflakeBaseConfig, OpenAIGPTConfig):
    """
    Snowflake Cortex REST API — unified provider.

    Auto-routes based on model name:
      - Claude models → /api/v2/cortex/v1/messages (Anthropic Messages format)
      - All others   → /api/v2/cortex/v1/chat/completions (OpenAI format)

    Auth:
        PAT:  api_key="pat/<token>"  →  X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN
        JWT:  api_key="<jwt>"        →  X-Snowflake-Authorization-Token-Type: KEYPAIR_JWT
    """

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        params: Final = [
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "stream",
            "tools",
            "tool_choice",
        ]
        if is_snowflake_claude_model(model):
            params.append("thinking")
        else:
            params.append("stream_options")
        name: Final = model.lower().removeprefix("snowflake/")
        if name.startswith("openai-"):
            params.extend(_OPENAI_MODEL_PARAMS)
            if _is_openai_reasoning_model(name):
                params.append("reasoning_effort")
            else:
                params.extend(_OPENAI_NON_REASONING_MODEL_PARAMS)
        return params

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],  # mutable-ok: SnowflakeBaseConfig.map_openai_params signature
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: SnowflakeBaseConfig.map_openai_params signature
        takes_effort: Final = "reasoning_effort" in self.get_supported_openai_params(model)
        return super().map_openai_params(
            non_default_params=(
                _with_accepted_reasoning_effort(non_default_params, model, drop_params or litellm.drop_params is True)
                if takes_effort
                else non_default_params
            ),
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        route: Final = _CORTEX_MESSAGES_ROUTE if is_snowflake_claude_model(model) else _CORTEX_CHAT_COMPLETIONS_ROUTE
        if api_base:
            rewritten_url: Final = _rewrite_full_cortex_endpoint_url(api_base, route)
            if rewritten_url is not None:
                return rewritten_url
        resolved_base: Final = self._get_api_base(api_base, optional_params)
        return join_api_base(resolved_base, route)

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        headers = super().validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
        if is_snowflake_claude_model(model):
            headers["anthropic-version"] = ANTHROPIC_VERSION
        return headers

    def _transform_tools_to_anthropic(self, tools: list[dict]) -> list[dict[str, object]]:
        """
        Convert tools from OpenAI format to Anthropic format.

        OpenAI: {"type": "function", "function": {"name": ..., "parameters": {...}}}
        Anthropic: {"name": ..., "description": ..., "input_schema": {...}}
        """
        anthropic_tools: Final = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                func = tool["function"]
                anthropic_tool: dict[str, object] = {
                    "name": func.get("name", ""),
                }
                if "description" in func:
                    anthropic_tool["description"] = func["description"]
                if "parameters" in func:
                    anthropic_tool["input_schema"] = _clean_input_schema(func["parameters"])
                else:
                    anthropic_tool["input_schema"] = {
                        "type": "object",
                        "properties": {},
                    }
                anthropic_tools.append(anthropic_tool)
            else:
                anthropic_tools.append(
                    {**tool, "input_schema": _clean_input_schema(tool["input_schema"])}
                    if "input_schema" in tool
                    else tool
                )
        return anthropic_tools

    def _extract_system_and_messages(
        self, messages: list[AllMessageValues]
    ) -> tuple[list[dict[str, object]] | None, list[dict[str, object]]]:
        """
        Split messages into system prompt and conversation turns for Anthropic format.

        - system messages → collected and joined (preserves guardrail prompts)
        - assistant messages with tool_calls → tool_use content blocks
        - tool role messages → user role with tool_result content blocks
        """
        system_parts: Final[list[dict[str, object]]] = []  # mutable-ok: JSON wire messages
        conversation: Final[list[dict[str, object]]] = []  # mutable-ok: JSON wire messages

        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "")
                content: object = msg.get("content", "")
                msg_cache_control: object = msg.get("cache_control")
            else:
                role = getattr(msg, "role", "")
                content = getattr(msg, "content", "")
                msg_cache_control = getattr(msg, "cache_control", None)

            if role == "system":
                if isinstance(content, str) and content:
                    system_parts.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    system_parts.extend(
                        {
                            "type": "text",
                            "text": block.get("text", ""),
                            **({"cache_control": block["cache_control"]} if "cache_control" in block else {}),
                        }
                        for block in content
                        if isinstance(block, Mapping) and block.get("type") == "text"
                    )
            elif role == "assistant":
                tool_calls: object = (
                    msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
                )
                thinking_blocks = _signed_thinking_blocks(msg)
                written_order = _thinking_and_text_in_written_order(msg, content)
                if tool_calls:
                    content_blocks: list[dict[str, object]] = [  # mutable-ok: JSON wire blocks
                        *(written_order or thinking_blocks)
                    ]
                    if content and written_order is None:
                        content_blocks.append({"type": "text", "text": content})
                    for tc in iter_items(tool_calls):
                        func = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", {})
                        tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
                        func_name = func.get("name", "") if isinstance(func, dict) else getattr(func, "name", "")
                        func_args = (
                            func.get("arguments", "{}") if isinstance(func, dict) else getattr(func, "arguments", "{}")
                        )
                        try:
                            input_data = json.loads(func_args) if isinstance(func_args, str) else func_args
                        except (json.JSONDecodeError, TypeError):
                            input_data = {}
                        content_blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc_id,
                                "name": func_name,
                                "input": input_data,
                            }
                        )
                    conversation.append({"role": "assistant", "content": content_blocks})
                elif written_order is not None:
                    conversation.append({"role": "assistant", "content": written_order})
                elif thinking_blocks:
                    thinking_content = (
                        [
                            *thinking_blocks,
                            *copy.deepcopy(content),
                        ]
                        if isinstance(content, list)
                        else [*thinking_blocks, *([{"type": "text", "text": content}] if content else [])]
                    )
                    conversation.append({"role": "assistant", "content": thinking_content})
                else:
                    conversation.append({"role": "assistant", "content": content})
            elif role == "tool":
                tool_call_id_value = (
                    msg.get("tool_call_id", "") if isinstance(msg, dict) else getattr(msg, "tool_call_id", "")
                )
                tool_call_id = tool_call_id_value if isinstance(tool_call_id_value, str) else ""
                tool_result_block = _convert_tool_result_to_anthropic(content, tool_call_id, msg_cache_control)
                if (
                    conversation
                    and conversation[-1]["role"] == "user"
                    and isinstance(conversation[-1]["content"], list)
                    and conversation[-1]["content"]
                    and conversation[-1]["content"][0].get("type") == "tool_result"
                ):
                    conversation[-1]["content"].append(tool_result_block)
                else:
                    conversation.append({"role": "user", "content": [tool_result_block]})
            else:
                conversation.append(
                    {
                        "role": role,
                        "content": _convert_media_blocks_to_anthropic(content),
                    }
                )

        system: Final[list[dict] | None] = system_parts if system_parts else None  # mutable-ok: JSON wire messages
        return system, conversation

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        stream: Final[bool] = optional_params.pop("stream", False) or False
        extra_body: Final = optional_params.pop("extra_body", {})

        if is_snowflake_claude_model(model):
            return self._transform_request_anthropic(model, messages, optional_params, stream, extra_body)
        return self._transform_request_openai(model, messages, optional_params, stream, extra_body)

    @property
    def uses_async_transform_request(self) -> bool:
        return True

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: dict[str, object],  # mutable-ok: BaseConfig signature
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        inlined_messages: Final = (
            await async_inline_remote_media(messages) if is_snowflake_claude_model(model) else messages
        )
        return self.transform_request(model, inlined_messages, optional_params, litellm_params, headers)

    def _transform_request_openai(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        stream: bool,
        extra_body: Mapping[str, object],
    ) -> dict[str, object]:
        """OpenAI format for /chat/completions endpoint."""
        max_tokens: Final = optional_params.pop("max_tokens", None)
        max_completion_tokens: Final = optional_params.pop("max_completion_tokens", None)
        resolved_max: Final = max_completion_tokens or max_tokens

        body: Final[dict[str, object]] = {
            "model": model.removeprefix("snowflake/"),
            "messages": [without_text_offsets(message) for message in messages],
            "stream": stream,
            **optional_params,
            **extra_body,
        }

        if resolved_max is not None:
            body["max_completion_tokens"] = resolved_max

        return body

    def _transform_tool_choice_to_anthropic(self, tool_choice: object) -> Mapping[str, object]:
        """
        Convert tool_choice from OpenAI format to Anthropic format.

        OpenAI string values: "auto", "required", "none"
        OpenAI dict: {"type": "function", "function": {"name": "..."}}
        Anthropic: {"type": "auto"}, {"type": "any"}, {"type": "tool", "name": "..."}
        """
        if isinstance(tool_choice, str):
            mapping: Final = {
                "auto": {"type": "auto"},
                "required": {"type": "any"},
                "none": {"type": "none"},
            }
            return mapping.get(tool_choice, {"type": "auto"})
        elif isinstance(tool_choice, dict):
            if tool_choice.get("type") == "function":
                func: Final = tool_choice.get("function", {})
                return {"type": "tool", "name": func.get("name", "")}
            return tool_choice
        return {"type": "auto"}

    def _transform_request_anthropic(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        stream: bool,
        extra_body: Mapping[str, object],
    ) -> dict[str, object]:
        """Anthropic Messages format for /messages endpoint."""
        passthrough_system: Final = optional_params.pop("system", None)
        extracted_system, conversation = self._extract_system_and_messages(messages)
        system: Final = passthrough_system if passthrough_system is not None else extracted_system

        if "tools" in optional_params:
            optional_params["tools"] = self._transform_tools_to_anthropic(optional_params["tools"])

        if "tool_choice" in optional_params:
            optional_params["tool_choice"] = self._transform_tool_choice_to_anthropic(optional_params["tool_choice"])

        max_completion_tokens: Final = optional_params.pop("max_completion_tokens", None)
        if max_completion_tokens and "max_tokens" not in optional_params:
            optional_params["max_tokens"] = max_completion_tokens

        model_name: Final = model.removeprefix("snowflake/")

        body: Final[dict[str, object]] = normalize_cache_control_in_anthropic_payload(  # mutable-ok: JSON wire body
            {
                "model": model_name,
                "messages": conversation,
                "stream": stream,
                **optional_params,
                **extra_body,
            }
        )
        if system is not None:
            body["system"] = normalize_cache_control_in_anthropic_payload({"system": system})["system"]

        if "max_tokens" not in body:
            body["max_tokens"] = 4096  # reasonable default; Anthropic API max varies by model

        return body

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: object,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        if is_snowflake_claude_model(model):
            return self._transform_response_anthropic(
                model, raw_response, model_response, logging_obj, request_data, messages
            )
        return self._transform_response_openai(model, raw_response, model_response, logging_obj, request_data, messages)

    def _transform_response_openai(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
    ) -> ModelResponse:
        """Parse standard OpenAI chat completions response."""
        response_json: Final = _decoded_chat_completions(raw_response)

        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response=response_json,
            additional_args={"complete_input_dict": request_data},
        )

        returned_response: Final = ModelResponse(**response_json)
        returned_response.model = "snowflake/" + (returned_response.model or "")
        set_hidden_param(returned_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "snowflake/")

        if model is not None:
            returned_response.hidden_params["model"] = model

        return returned_response

    def _transform_response_anthropic(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
    ) -> ModelResponse:
        """Parse Anthropic Messages response into OpenAI format."""
        response_json: Final = _decoded_messages(raw_response)

        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response=response_json,
            additional_args={"complete_input_dict": request_data},
        )

        anthropic_config: Final = AnthropicConfig()
        text_content, _, thinking_blocks, reasoning_content, tool_calls, _, _, _ = (
            anthropic_config.extract_response_content(completion_response=dict(response_json))
        )

        _stop_reason_map: Final = {
            "end_turn": "stop",
            "max_tokens": "length",
            "tool_use": "tool_calls",
            "stop_sequence": "stop",
        }
        finish_reason: Final = _stop_reason_map.get(response_json.get("stop_reason", "end_turn"), "stop")

        message: Final = Message(
            content=text_content or None,
            role="assistant",
            tool_calls=tool_calls or None,
            thinking_blocks=thinking_blocks,
            reasoning_content=reasoning_content,
        )

        choice: Final = Choices(
            finish_reason=finish_reason,
            index=0,
            message=message,
        )

        # Cortex reports prompt-cache creation/read counts alongside input_tokens; the
        # shared calculator folds them into prompt_tokens_details so cached input is
        # visible and billed at its own rate.
        usage: Final = anthropic_config.calculate_usage(
            usage_object=response_json.get("usage", {}),
            reasoning_content=reasoning_content,
            completion_response=dict(response_json),
        )

        model_response.choices = [choice]
        model_response.usage = usage
        model_response.model = "snowflake/" + response_json.get("model", model)
        set_hidden_param(model_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "snowflake/")
        model_response.id = response_json.get("id", "")

        if model is not None:
            model_response.hidden_params["model"] = model

        return model_response

    def get_model_response_iterator(
        self,
        streaming_response: object,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "SnowflakeStreamingHandler":
        return SnowflakeStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )


def _openai_chunk_usage(chunk: Mapping[str, object]) -> ChatCompletionUsageBlock | None:
    usage: Final = as_str_mapping(chunk.get("usage"))
    if usage is None:
        return None
    prompt_tokens: Final = usage.get("prompt_tokens")
    completion_tokens: Final = usage.get("completion_tokens")
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    total_tokens: Final = usage.get("total_tokens")
    prompt_details: Final = as_str_mapping(usage.get("prompt_tokens_details"))
    completion_details: Final = as_str_mapping(usage.get("completion_tokens_details"))
    return ChatCompletionUsageBlock(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens if isinstance(total_tokens, int) else prompt_tokens + completion_tokens,
        prompt_tokens_details=None if prompt_details is None else dict(prompt_details),
        completion_tokens_details=None if completion_details is None else dict(completion_details),
    )


def _exceeds_generic_chunk(chunk: Mapping[str, object]) -> bool:
    """GenericStreamingChunk has no refusal field and holds one tool call."""
    choices: Final = as_object_list(chunk.get("choices"))
    choice: Final = (as_str_mapping(choices[0]) if choices else None) or {}
    delta: Final = as_str_mapping(choice.get("delta")) or {}
    return bool(delta.get("refusal")) or len(as_object_list(delta.get("tool_calls")) or ()) > 1


class SnowflakeStreamingHandler(BaseModelResponseIterator):
    """
    Parse streaming events from both Snowflake endpoints.

    - /chat/completions: OpenAI SSE format (has "choices" key)
    - /messages: Anthropic SSE format (has "type" key like content_block_delta)
    """

    def __init__(
        self,
        streaming_response: object,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        super().__init__(streaming_response=streaming_response, sync_stream=sync_stream)
        # Cortex streams the Anthropic SSE dialect on /messages, so its events are parsed
        # by Anthropic's own parser: thinking deltas, signatures and prompt-cache usage
        # all arrive the way they do on every other Anthropic-dialect provider.
        self._anthropic_parser: Final = AnthropicStreamParser(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )
        self._openai_parser: Final = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=sync_stream
        )

    def chunk_parser(self, chunk: dict[str, object]) -> GenericStreamingChunk | ModelResponseStream:
        if _exceeds_generic_chunk(chunk):
            return self._openai_parser.chunk_parser(chunk)  # pyright: ignore[reportUnknownMemberType]  # takes a bare dict
        if "choices" in chunk:
            return self._parse_openai_chunk(chunk, _openai_chunk_usage(chunk))
        return self._anthropic_parser.chunk_parser(chunk)

    def _parse_openai_chunk(self, chunk: dict, usage: ChatCompletionUsageBlock | None) -> GenericStreamingChunk:
        choices: Final = chunk.get("choices", [])
        if not choices:
            return GenericStreamingChunk(
                text="",
                is_finished=False,
                finish_reason="",
                usage=usage,
                index=0,
                tool_use=None,
            )

        choice: Final = choices[0]
        delta: Final = choice.get("delta", {})
        finish_reason: Final = choice.get("finish_reason") or ""
        text: Final = delta.get("content") or ""

        tool_use = None
        tool_calls: Final = delta.get("tool_calls")
        if tool_calls:
            tc: Final = tool_calls[0]
            func: Final = tc.get("function", {})
            tool_use = ChatCompletionToolCallChunk(
                id=tc.get("id", ""),
                type="function",
                function={
                    "name": func.get("name", ""),
                    "arguments": func.get("arguments", ""),
                },
                index=tc.get("index", 0),
            )

        return GenericStreamingChunk(
            text=text,
            is_finished=finish_reason != "",
            finish_reason=finish_reason,
            usage=usage,
            index=choice.get("index", 0),
            tool_use=tool_use,
        )
