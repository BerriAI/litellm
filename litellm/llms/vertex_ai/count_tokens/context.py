import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm.litellm_core_utils.prompt_templates.factory import chat_completion_tools_for
from litellm.litellm_core_utils.tool_fields import truncate_tool_name
from litellm.types.llms.anthropic import AnthropicMessagesTextParam
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.vertex_ai import ContentType
from litellm.types.utils import TokenCountMessagesFormat, TokenCountResponse

if TYPE_CHECKING:
    from litellm.exceptions import APIError
    from litellm.llms.anthropic.messages.context_management.inference_view import InferenceRequestViewError


@dataclass(frozen=True, slots=True)
class VertexGeminiCountContext:
    system_instruction: Mapping[str, object] | None
    tools: tuple[Mapping[str, object], ...] | None


@dataclass(frozen=True, slots=True)
class VertexGeminiCountContextError:
    error_message: str
    status_code: int = 400


_SYSTEM_BLOCKS: Final = TypeAdapter(tuple[AnthropicMessagesTextParam, ...])
_TOOLS: Final = TypeAdapter(tuple[Mapping[str, JsonValue], ...])
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_VERTEX_TOOL_KEYS: Final = MappingProxyType(
    {
        "function_declarations": "functionDeclarations",
        "url_context": "urlContext",
        "code_execution": "codeExecution",
    }
)


_INVALID_SYSTEM: Final = VertexGeminiCountContextError(
    error_message="Gemini system instructions only support text blocks."
)


def _system_parts(
    system: object | None,
) -> tuple[Mapping[str, JsonValue], ...] | VertexGeminiCountContextError:
    if system is None:
        return ()
    if isinstance(system, str):
        return ({"text": system},) if system else ()
    try:
        blocks: Final = _SYSTEM_BLOCKS.validate_python(system)
    except ValidationError:
        return _INVALID_SYSTEM
    return tuple({"text": block["text"]} for block in blocks)


_INVALID_TOOLS: Final = VertexGeminiCountContextError(
    error_message="tools must be a list of objects, and each function tool needs a JSON object schema."
)


def _has_object_schema(tool: Mapping[str, JsonValue]) -> bool:
    function: Final = tool.get("function")
    schema: Final = (
        function.get("parameters") if isinstance(function, dict) else tool.get("input_schema", tool.get("parameters"))
    )
    return schema is None or isinstance(schema, dict)


def _is_function_tool(tool: Mapping[str, JsonValue]) -> bool:
    return isinstance(tool.get("name"), str) or "input_schema" in tool or "function" in tool


def _map_function_tools(
    tools: object | None,
    model: str,
    allow_parameters_json_schema: bool,
    custom_llm_provider: str | None = None,
    chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
    extra_body: object = None,
) -> tuple[Mapping[str, object], ...] | None | VertexGeminiCountContextError:
    try:
        tool_values: Final = _TOOLS.validate_python(tools or ())
    except ValidationError:
        return _INVALID_TOOLS
    function_tools: Final = tuple(tool for tool in tool_values if _is_function_tool(tool))
    if not function_tools:
        return None
    if not all(_has_object_schema(tool) for tool in function_tools):
        return _INVALID_TOOLS

    from litellm.llms.vertex_ai.common_utils import gemini_row_flag, with_integer_enums_that_fit
    from litellm.llms.vertex_ai.gemini.transformation import (
        caller_asks_for_json,
        caller_tool_config,
        tools_fit_for_the_sent_request,
    )
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
        gemini_tool_config_for,
        gemini_tools_budget_view,
    )

    chat_tools: Final = tuple(
        chat_tool for tool in function_tools for chat_tool in chat_completion_tools_for(tool)
    )  # comprehension-ok: flattens each tool's translation
    config: Final = VertexGeminiConfig()
    budgeted_part: Final = gemini_tools_budget_view(
        {
            "tools": list(chat_tools),
            "tool_choice": chat_params.get("tool_choice"),
            "response_format": chat_params.get("response_format"),
        },
        lambda: config.function_tools_without_enum_rewrites(chat_tools, allow_parameters_json_schema),
    )
    try:
        mapped_tools: Final = with_integer_enums_that_fit(
            lambda send_integer_enums: config.map_function(
                value=[dict(tool) for tool in chat_tools],
                optional_params={},
                send_integer_enums=send_integer_enums,
                allow_parameters_json_schema=allow_parameters_json_schema,
                budgeted_part=budgeted_part,
            ),
            gemini_row_flag(model, "gemini_supports_integer_enums", custom_llm_provider=custom_llm_provider),
            budgeted_part,
        )
    except (AttributeError, TypeError, ValueError):
        return _INVALID_TOOLS
    sent_tools: Final = _TOOLS.validate_python(
        tools_fit_for_the_sent_request(
            _JSON.validate_python(mapped_tools),
            gemini_tool_config_for(
                chat_params.get("tool_choice"), _JSON.validate_python([dict(tool) for tool in chat_tools])
            ),
            caller_tool_config(extra_body),
            caller_asks_for_json(extra_body),
            model,
            custom_llm_provider,
        )
    )
    return tuple(
        MappingProxyType({_VERTEX_TOOL_KEYS.get(key, key): value for key, value in tool.items()}) for tool in sent_tools
    )


_ANTHROPIC_TOOL_CHOICES: Final = MappingProxyType({"any": "required", "auto": "auto", "none": "none"})


def _anthropic_tool_choice(tool_choice: JsonValue) -> JsonValue:
    match tool_choice:
        case {"type": "tool", "name": str() as name}:
            return {"type": "function", "function": {"name": truncate_tool_name(name)}}
        case {"type": str() as choice} if choice in _ANTHROPIC_TOOL_CHOICES:
            return _ANTHROPIC_TOOL_CHOICES[choice]
        case _:
            return None


def _anthropic_structured_output_schema(output_format: JsonValue) -> JsonValue:
    match output_format:
        case {"type": "json_schema", "schema": dict() as schema} if schema:
            return schema
        case _:
            return None


def _anthropic_call_params(count_options: Mapping[str, JsonValue], output_format: JsonValue) -> Mapping[str, JsonValue]:
    output_config: Final = count_options.get("output_config")
    schema: Final = _anthropic_structured_output_schema(
        output_format or (output_config.get("format") if isinstance(output_config, dict) else None)
    )
    tool_choice: Final = _anthropic_tool_choice(count_options.get("tool_choice"))
    return MappingProxyType(
        {
            **({} if tool_choice is None else {"tool_choice": tool_choice}),
            **(
                {}
                if schema is None
                else {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "structured_output", "schema": schema},
                    }
                }
            ),
        }
    )


def gemini_count_call_params(
    messages_format: TokenCountMessagesFormat,
    chat_params: Mapping[str, JsonValue],
    count_options: Mapping[str, JsonValue],
    output_format: JsonValue,
) -> Mapping[str, JsonValue]:
    return chat_params if messages_format == "openai" else _anthropic_call_params(count_options, output_format)


def vertex_gemini_count_context(
    system: object | None,
    tools: object | None,
    model: str,
    allow_parameters_json_schema: bool = True,
    *,
    custom_llm_provider: str = "vertex_ai",
    chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
    extra_body: object = None,
) -> VertexGeminiCountContext | VertexGeminiCountContextError:
    system_parts: Final = _system_parts(system)
    if isinstance(system_parts, VertexGeminiCountContextError):
        return system_parts
    function_tools: Final = _map_function_tools(
        tools, model, allow_parameters_json_schema, custom_llm_provider, chat_params, extra_body
    )
    if isinstance(function_tools, VertexGeminiCountContextError):
        return function_tools
    return VertexGeminiCountContext(
        system_instruction=MappingProxyType({"parts": system_parts}) if system_parts else None,
        tools=function_tools,
    )


def unconvertible_messages_error(
    messages: Sequence[Mapping[str, object]] | None, messages_format: TokenCountMessagesFormat
) -> VertexGeminiCountContextError | None:
    from litellm.llms.anthropic.messages.convertible_blocks import unconvertible_blocks_error

    error_message: Final = unconvertible_blocks_error(messages, messages_format)
    return None if error_message is None else VertexGeminiCountContextError(error_message=error_message)


def malformed_messages_error(
    messages: Sequence[Mapping[str, object]] | None,
    messages_format: TokenCountMessagesFormat,
    deployment: Mapping[str, object] | None,
) -> VertexGeminiCountContextError | None:
    from litellm.llms.anthropic.messages.convertible_blocks import malformed_text_count_error

    error_message: Final = malformed_text_count_error(messages, messages_format, deployment)
    return None if error_message is None else VertexGeminiCountContextError(error_message=error_message)


def count_context_error_response(
    error: "VertexGeminiCountContextError | InferenceRequestViewError", request_model: str, model_used: str
) -> TokenCountResponse:
    return TokenCountResponse(
        total_tokens=0,
        request_model=request_model,
        model_used=model_used,
        tokenizer_type="gemini",
        error=True,
        error_message=error.error_message,
        status_code=error.status_code,
        rejected_before_provider_call=True,
    )


def provider_error_response(error: "APIError", request_model: str, model_used: str) -> TokenCountResponse:
    return TokenCountResponse(
        total_tokens=0,
        request_model=request_model,
        model_used=model_used,
        tokenizer_type="gemini",
        error=True,
        error_message=error.message,
        status_code=error.status_code,
    )


def _chat_messages(
    messages: Sequence[Mapping[str, object]],
    messages_format: TokenCountMessagesFormat,
    model: str,
    custom_llm_provider: Literal["vertex_ai", "gemini"],
) -> Sequence[AllMessageValues]:
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter

    match messages_format:
        case "anthropic":
            return LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
                messages=list(messages),  # pyright: ignore[reportArgumentType]  # raw Anthropic body, read the way /v1/messages inference reads it
                model=model,
                custom_llm_provider=custom_llm_provider,
            )
        case "openai":
            return copy.deepcopy(list(messages))  # pyright: ignore[reportReturnType]  # chat messages from the request, copied because the AI Studio conversion rewrites them in place
        case _:
            assert_never(messages_format)


async def gemini_count_contents(
    messages: Sequence[Mapping[str, object]],
    messages_format: TokenCountMessagesFormat,
    model: str,
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    litellm_params: Mapping[str, object],
) -> Sequence[ContentType] | VertexGeminiCountContextError:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.asyncify import asyncify
    from litellm.litellm_core_utils.prompt_templates.image_handling import async_inline_remote_media
    from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
    from litellm.llms.vertex_ai.gemini.transformation import should_inline_remote_media
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    config: Final = GoogleAIStudioGeminiConfig() if custom_llm_provider == "gemini" else VertexGeminiConfig()
    try:
        chat_messages: Final = await async_inline_remote_media(
            list(_chat_messages(messages, messages_format, model, custom_llm_provider)),
            should_inline=should_inline_remote_media(custom_llm_provider),
        )
        return await asyncify(config.transform_messages)(
            messages=chat_messages, model=model, litellm_params=dict(litellm_params)
        )
    except BadRequestError as error:
        return VertexGeminiCountContextError(error_message=error.message)
