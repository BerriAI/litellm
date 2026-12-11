"""
OpenAI Responses API token counting transformation logic.

This module handles the transformation of requests to OpenAI's /v1/responses/input_tokens endpoint.
"""

import copy
from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Literal, Protocol, TypeAlias

from openai.types.responses.input_token_count_params import InputTokenCountParams
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, iter_items, require_attributes
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_custom_tool_format_to_responses_shape,
)
from litellm.litellm_core_utils.tool_fields import DropPolicy
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.messages.convertible_blocks import malformed_text_error
from litellm.llms.anthropic.messages.native.utils import normalize_native_messages
from litellm.llms.anthropic.messages.responses_adapters.transformation import (
    LiteLLMAnthropicToResponsesAPIAdapter,
)
from litellm.llms.vertex_ai.gemini.web_search_calls import is_gemini_web_search_call
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.anthropic import AnthropicMessagesRequest, AnthropicOutputSchema
from litellm.types.llms.openai import ResponsesAPIRequestParams, replayable_responses_input
from litellm.types.utils import LlmProviders, all_litellm_params, is_custom_tool_fields
from litellm.utils import responses_input_without_foreign_thought_signatures


class ResponsesInputTextPart(TypedDict):
    type: ReadOnly[Literal["input_text"]]
    text: ReadOnly[str]


class ResponsesInputImagePart(TypedDict):
    type: ReadOnly[Literal["input_image"]]
    image_url: ReadOnly[str]
    detail: ReadOnly[str]


class ResponsesInputFilePart(TypedDict):
    type: ReadOnly[Literal["input_file"]]
    filename: ReadOnly[str]
    file_data: ReadOnly[str]


ResponsesInputPart = ResponsesInputTextPart | ResponsesInputImagePart | ResponsesInputFilePart

ResponsesContentRole = Literal["user", "assistant"]

ResponsesCountRequestParts: TypeAlias = tuple[
    tuple[Mapping[str, object], ...],
    str | None,
    tuple[Mapping[str, object], ...] | None,
    Mapping[str, object] | None,
]
_RESPONSES_COUNT_REQUEST_PARTS: Final = TypeAdapter(ResponsesCountRequestParts)
_TRANSLATED_REQUEST: Final = TypeAdapter(Mapping[str, object])


class _AnthropicCountMessage(TypedDict):
    role: ReadOnly[str]


_ANTHROPIC_COUNT_MESSAGES: Final = TypeAdapter(tuple[_AnthropicCountMessage, ...])


class _FieldReader(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


class _FunctionFields(_FieldReader, Protocol):
    def __contains__(self, key: object, /) -> bool: ...

    def __getitem__(self, key: str, /) -> object: ...


def _field_reader(value: object) -> _FieldReader:
    return require_attributes(value, _FieldReader, "get")


def _function_fields(value: object) -> _FunctionFields:
    return require_attributes(value, _FunctionFields, "get", "__contains__", "__getitem__")


def _is_custom_tool_call(tool_call: _FieldReader) -> bool:
    return is_custom_tool_fields(tool_call.get("type"), tool_call.get("function"), tool_call.get("custom"))


def _assistant_tool_calls(messages: Sequence[Mapping[str, object]]) -> Iterable[_FieldReader]:
    for msg in messages:
        tool_calls = msg.get("tool_calls")
        if msg.get("role") == "assistant" and tool_calls:
            yield from (_field_reader(tool_call) for tool_call in iter_items(tool_calls))


def _payload_name_and_text(payload: object, text_key: str) -> tuple[object, object]:
    if has_attributes(payload, _FieldReader, "get"):
        return payload.get("name", ""), payload.get(text_key, "")
    return "", "" if payload is None else str(payload)


def _custom_tool_call_ids(messages: Sequence[Mapping[str, object]]) -> frozenset[str]:
    call_ids: Final = (
        tool_call.get("id") for tool_call in _assistant_tool_calls(messages) if _is_custom_tool_call(tool_call)
    )
    return frozenset(call_id for call_id in call_ids if isinstance(call_id, str))


def _responses_tool_call_item(tool_call: _FieldReader) -> Mapping[str, object]:
    call_id: Final = tool_call.get("id", "")
    if _is_custom_tool_call(tool_call):
        custom_name, tool_input = _payload_name_and_text(tool_call.get("custom"), "input")
        return {"type": "custom_tool_call", "call_id": call_id, "name": custom_name, "input": tool_input}
    function_name, arguments = _payload_name_and_text(tool_call.get("function"), "arguments")
    return {"type": "function_call", "call_id": call_id, "name": function_name, "arguments": arguments}


def _responses_custom_tool_format(raw_format: object) -> object:
    format_obj: Final = as_str_mapping(raw_format)
    return convert_custom_tool_format_to_responses_shape(format_obj) if format_obj is not None else raw_format


def _responses_custom_tool(custom: Mapping[str, object]) -> Mapping[str, object]:
    description: Final = custom.get("description")
    raw_format: Final = custom.get("format")
    return {
        "type": "custom",
        "name": custom.get("name", ""),
        **({"description": description} if description is not None else {}),
        **({"format": _responses_custom_tool_format(raw_format)} if raw_format is not None else {}),
    }


_ANTHROPIC_OUTPUT_SCHEMA: Final = TypeAdapter(AnthropicOutputSchema)


def _anthropic_output_schema(output_format: JsonValue) -> AnthropicOutputSchema | None:
    try:
        return _ANTHROPIC_OUTPUT_SCHEMA.validate_python(output_format)
    except ValidationError:
        return None


def _chat_image_block_to_responses_part(image_url: object) -> ResponsesInputImagePart | None:
    image_mapping: Final = as_str_mapping(image_url)
    url: Final = image_mapping.get("url") if image_mapping is not None else image_url
    if not isinstance(url, str) or not url:
        return None
    detail: Final = image_mapping.get("detail") if image_mapping is not None else None
    part: Final[ResponsesInputImagePart] = {
        "type": "input_image",
        "image_url": url,
        "detail": detail if isinstance(detail, str) and detail else "auto",
    }
    return part


def _chat_file_block_to_responses_part(file_value: object) -> ResponsesInputFilePart | None:
    """Only an inline file round trips: OpenAI rejects `file_data` without the `filename` beside it."""
    file_mapping: Final = as_str_mapping(file_value)
    if file_mapping is None:
        return None
    filename: Final = file_mapping.get("filename")
    file_data: Final = file_mapping.get("file_data")
    if not isinstance(filename, str) or not filename or not isinstance(file_data, str) or not file_data:
        return None
    part: Final[ResponsesInputFilePart] = {
        "type": "input_file",
        "filename": filename,
        "file_data": file_data,
    }
    return part


def _chat_block_to_responses_part(block: object, role: ResponsesContentRole) -> ResponsesInputPart | None:
    if isinstance(block, str):
        bare: Final[ResponsesInputTextPart] = {"type": "input_text", "text": block}
        return bare
    block_mapping: Final = as_str_mapping(block)
    if block_mapping is None:
        return None
    match block_mapping.get("type"):
        case "text":
            text_value: Final = block_mapping.get("text")
            text: Final[ResponsesInputTextPart] = {
                "type": "input_text",
                "text": text_value if isinstance(text_value, str) else "",
            }
            return text
        case "image_url" if role == "user":
            return _chat_image_block_to_responses_part(block_mapping.get("image_url"))
        case "file" if role == "user":
            return _chat_file_block_to_responses_part(block_mapping.get("file"))
        case _:
            return None


def chat_content_blocks_to_responses_content(
    content: Sequence[object],
    role: ResponsesContentRole,
) -> str | tuple[ResponsesInputPart, ...]:
    """Text-only content collapses to a joined string, which every role accepts and counts identically.

    Only a user turn may carry an image or file part: the Responses API rejects any part but
    output_text and refusal inside an assistant turn.
    """
    parts: Final = tuple(
        part for part in (_chat_block_to_responses_part(block, role) for block in content) if part is not None
    )
    if any(part["type"] != "input_text" for part in parts):
        return parts
    return "\n".join(part["text"] for part in parts if part["type"] == "input_text")


class OpenAICountTokensConfig:
    """
    Configuration and transformation logic for OpenAI Responses API token counting.

    OpenAI Responses API Token Counting Specification:
    - Endpoint: POST https://api.openai.com/v1/responses/input_tokens
    - Response: {"input_tokens": <number>}
    """

    def get_openai_count_tokens_endpoint(self, api_base: str | None = None) -> str:
        base: Final = api_base or "https://api.openai.com/v1"
        return join_api_base(base, "responses/input_tokens")

    def transform_request_to_count_tokens(
        self,
        model: str,
        input: str | Sequence[object],
        tools: Sequence[Mapping[str, object]] | None = None,
        instructions: str | None = None,
        text: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """
        Transform request to OpenAI Responses API token counting format.

        The Responses API uses `input` (not `messages`) and `instructions` (not `system`).
        """
        request: Final[dict[str, object]] = {
            "model": model,
            "input": input,
        }

        if instructions is not None:
            request["instructions"] = instructions

        if tools is not None:
            request["tools"] = self._transform_tools_for_responses_api([dict(tool) for tool in tools])

        if text is not None:
            request["text"] = text

        return request

    def get_required_headers(self, api_key: str) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    def validate_request(self, model: str, input: str | Sequence[object]) -> None:
        if not model:
            raise ValueError("model parameter is required")

        if not input:
            raise ValueError("input parameter is required")

    @staticmethod
    def _transform_tools_for_responses_api(
        tools: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        """
        Transform OpenAI chat and Anthropic tools to Responses API tools format.

        Chat format:  {"type": "function", "function": {"name": "...", "parameters": {...}}}
        Anthropic format:  {"name": "...", "input_schema": {...}}
        Responses format: {"type": "function", "name": "...", "parameters": {...}}
        """
        transformed: Final[list[dict[str, object]]] = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                func = _function_fields(tool["function"])
                item: dict[str, object] = {
                    "type": "function",
                    "name": func.get("name", ""),
                    "description": func.get("description", ""),
                    "parameters": func.get("parameters", {}),
                }
                if "strict" in func:
                    item["strict"] = func["strict"]
                transformed.append(item)
            elif "input_schema" in tool and "name" in tool and tool.get("type") in (None, "custom"):
                transformed.append(
                    {
                        "type": "function",
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool["input_schema"],
                        "strict": bool(tool.get("strict")),
                    }
                )
            elif tool.get("type") == "custom" and (custom := as_str_mapping(tool.get("custom"))) is not None:
                transformed.append(dict(_responses_custom_tool(custom or tool)))
            else:
                # Pass through non-function tools (e.g., web_search, file_search)
                transformed.append(tool)
        return transformed

    @staticmethod
    def messages_to_responses_input(
        messages: Sequence[Mapping[str, object]],
    ) -> tuple[list[dict[str, object]], str | None]:
        """
        Convert standard chat messages format to OpenAI Responses API input format.

        Returns:
            (input_items, instructions) tuple where instructions is extracted
            from system/developer messages.
        """
        input_items: Final[list[dict[str, object]]] = []
        instructions_parts: Final[list[str]] = []
        custom_tool_call_ids: Final = _custom_tool_call_ids(messages)

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content") or ""

            if role in ("system", "developer"):
                # Extract system/developer messages as instructions
                if isinstance(content, str):
                    instructions_parts.append(content)
                elif isinstance(content, list):
                    # Handle content blocks - extract text
                    text_parts = []
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                        elif isinstance(block, str):
                            text_parts.append(block)
                    instructions_parts.append("\n".join(text_parts))
            elif role == "user":
                if isinstance(content, list):
                    content = chat_content_blocks_to_responses_content(content, "user")
                input_items.append({"role": "user", "content": content})
            elif role == "assistant":
                # Map tool_calls to Responses API function_call items
                tool_calls = msg.get("tool_calls")
                if isinstance(content, list):
                    content = chat_content_blocks_to_responses_content(content, "assistant")
                if content:
                    input_items.append({"role": "assistant", "content": content})
                if tool_calls:
                    input_items.extend(
                        dict(_responses_tool_call_item(_field_reader(tool_call)))
                        for tool_call in iter_items(tool_calls)
                    )
                elif not content:
                    input_items.append({"role": "assistant", "content": content})
            elif role == "tool":
                tool_call_id = msg.get("tool_call_id", "")
                input_items.append(
                    {
                        "type": "custom_tool_call_output"
                        if isinstance(tool_call_id, str) and tool_call_id in custom_tool_call_ids
                        else "function_call_output",
                        "call_id": tool_call_id,
                        "output": content if isinstance(content, str) else str(content),
                    }
                )

        instructions: Final = "\n".join(instructions_parts) if instructions_parts else None
        return input_items, instructions

    @staticmethod
    def malformed_anthropic_messages_error(
        messages: Sequence[Mapping[str, object]], *, drop_params: bool
    ) -> str | None:
        try:
            _ANTHROPIC_COUNT_MESSAGES.validate_python(messages)
        except ValidationError as e:
            return "; ".join(
                f"messages.{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in e.errors()
            )
        return None if drop_params else malformed_text_error(messages)

    @staticmethod
    def anthropic_messages_to_responses_input(
        model: str,
        messages: Sequence[Mapping[str, object]],
        system: object,
        tools: Sequence[Mapping[str, object]] | None,
        output_format: JsonValue = None,
        *,
        preserve_system_instructions: bool = False,
    ) -> ResponsesCountRequestParts:
        """Convert with the adapter /v1/messages inference uses, so the count sees the same input it bills."""
        anthropic_request: Final = AnthropicMessagesRequest(
            model=model,
            messages=normalize_native_messages(messages),
            system=system if isinstance(system, (str, list)) else None,
            tools=[dict(tool) for tool in tools] if tools else None,
            output_format=_anthropic_output_schema(output_format),
        )
        translated: Final = _TRANSLATED_REQUEST.validate_python(
            LiteLLMAnthropicToResponsesAPIAdapter().translate_request(
                anthropic_request,
                include_encrypted_reasoning=False,
                preserve_system_instructions=preserve_system_instructions,
            )
        )
        return OpenAICountTokensConfig.count_request_parts(
            ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(translated.get("input")),
            translated.get("instructions"),
            translated.get("tools"),
            translated.get("text"),
        )

    @staticmethod
    def count_request_parts(
        input_items: object, instructions: object, tools: object, text: object = None
    ) -> ResponsesCountRequestParts:
        return _RESPONSES_COUNT_REQUEST_PARTS.validate_python((input_items, instructions, tools, text))


_COUNT_FIELDS_THE_SDK_TYPE_OMITS: Final = frozenset({"prompt"})
_COUNT_REQUEST_FIELDS: Final = (
    InputTokenCountParams.__required_keys__ | InputTokenCountParams.__optional_keys__ | _COUNT_FIELDS_THE_SDK_TYPE_OMITS
)
_INFERENCE_REQUEST_FIELDS: Final = (
    ResponsesAPIRequestParams.__required_keys__ | ResponsesAPIRequestParams.__optional_keys__
)
_LITELLM_REQUEST_FIELDS: Final = frozenset((*all_litellm_params, "drop_params", "additional_drop_params"))


def _forwards(field: str, policy: DropPolicy) -> bool:
    if field in _LITELLM_REQUEST_FIELDS or field in policy.additional_drop_params:
        return False
    return field in _COUNT_REQUEST_FIELDS or (not policy.drop_params and field in _INFERENCE_REQUEST_FIELDS)


def _sendable_input(value: object) -> object:
    items: Final = as_object_list(value)
    if items is None:
        return value
    return [item for item in items if not is_gemini_web_search_call(item)]


def _restored(field: str, value: object, model: str, policy: DropPolicy) -> object:
    match field, value:
        case "input", _:
            return replayable_responses_input(
                responses_input_without_foreign_thought_signatures(
                    ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(
                        copy.deepcopy(_sendable_input(value))
                    ),
                    model,
                    LlmProviders.OPENAI.value,
                ),
                drops_set_created_by=policy.drop_params,
            )
        case "previous_response_id", str():
            return ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(value)
        case _:
            return value


def native_count_request(request: Mapping[str, object], model: str, policy: DropPolicy) -> Mapping[str, object]:
    forwarded: Final = {
        field: _restored(field, value, model, policy) for field, value in request.items() if _forwards(field, policy)
    }
    extra_body: Final = as_str_mapping(request.get("extra_body")) or {}
    nested_instructions: Final = {"instructions": extra_body["instructions"]} if "instructions" in extra_body else {}
    return {**forwarded, **nested_instructions, "model": model}
