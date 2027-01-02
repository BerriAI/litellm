"""
OpenAI Chat Completions Message Handler for Unified Guardrails

This module provides a class-based handler for OpenAI-format chat completions.
The class methods can be overridden for custom behavior.

Pattern Overview:
-----------------
1. Extract text content from messages/responses (both string and list formats)
2. Create async tasks to apply guardrails to each text segment
3. Track mappings to know where each response belongs
4. Apply guardrail responses back to the original structure

This pattern can be replicated for other message formats (e.g., Anthropic).
"""

import json
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import chain, groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Union, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    replayed_tool_search_tool_names,
)
from litellm.constants import JSON_MODE_PREAMBLE_TEXT_KEY
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.guardrail_token_map import loggable_reply
from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor, stream_chunk_builder
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_call_params,
    changed_server_tool_call_arguments,
    write_anthropic_hosted_web_call_arguments,
    write_anthropic_server_tool_calls,
    write_request_server_tool_calls,
)
from litellm.llms.base_llm.guardrail_translation.base_translation import (
    BaseTranslation,
    StreamingScanKey,
    StreamTransformSink,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    MessageTextSlot,
    blocked_chat_stream_usage,
    choice_payload,
    choice_refusal,
    effective_scan_only_tool_results_for_guardrail,
    effective_scan_tool_calls_as_text_for_guardrail,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    list_field,
    merge_guardrailed_scoped_messages,
    merge_returned_tools_into_request_tools,
    message_speech_styles,
    openai_tool_name,
    role_out_of_guardrail_scope,
    scoped_structured_message_indices,
    stream_item_field,
    stream_item_fingerprint,
    stream_item_items,
    tool_calls_in_guardrail_scope,
    unappliable_request_rewrite,
    with_speech_style,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantToolCall,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolParam,
)
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import (
    coerce_stream_holdback_value,
)
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    ChatCompletionTokenLogprob,
    ChoiceLogprobs,
    Choices,
    Delta,
    GenericGuardrailAPIInputs,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)

if TYPE_CHECKING:
    from fastapi import HTTPException

    from litellm.integrations.custom_guardrail import (
        CustomGuardrail,
        ModifyResponseException,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_REFUSAL_CONTENT_POSITION: Final = -1
_JSON_MODE_PREAMBLE_TEXT_POSITION: Final = -2
_REFUSAL_FIELD: Final = "refusal"


_MAX_FOLDS: Final = 8


class _StreamFold:
    """What a sampled round needs from the chunks the stream has delivered so far.

    A round reads the accumulated texts, the argument text each tool call has streamed and
    whether any call has appeared at all. Reading those back from the first chunk every round
    costs the length of the stream each time, so a stream of n chunks costs n squared over its
    rounds. The fold keeps the answers and advances over the chunks that arrived since the last
    round, which only a round on the same unmutated chunk list may reuse.
    """

    def __init__(self, source: Sequence[object]) -> None:
        self.source: Final = source
        self.folded = 0
        self.carries_tool_calls = False
        self.ended = False
        self.texts_by_choice: Final[dict[int, str]] = {}  # mutable-ok: the fold grows as chunks arrive
        self.texts_by_content: Final[dict[tuple[int, int | None], str]] = {}  # mutable-ok: grows per chunk
        self.arguments: Final[dict[tuple[int, int], str]] = {}  # mutable-ok: grows per chunk
        self.call_ids: Final[dict[tuple[int, int], str]] = {}  # mutable-ok: grows per chunk
        self.choices: Final[set[int]] = set()  # mutable-ok: grows per chunk

    def advance(self) -> "_StreamFold":
        arrived: Final = tuple(self.source)[self.folded :]
        for chunk in arrived:
            keys_content = isinstance(chunk, ModelResponseStream)
            choices = _stream_chunk_choices(chunk)
            if choices and stream_item_field(choices[0], "finish_reason") is not None:
                self.ended = True
            for choice in choices:
                self._fold_choice(choice, keys_content=keys_content)
        self.folded += len(arrived)
        return self

    def _fold_choice(self, choice: object, *, keys_content: bool) -> None:
        index: Final = cast(int, stream_item_field(choice, "index") or 0)  # cast-ok: a choice index is an int
        self.choices.add(index)
        self._fold_tool_calls(choice, index=index)
        holder: Final = (
            stream_item_field(choice, "delta")
            if isinstance(choice, litellm.StreamingChoices)
            else stream_item_field(choice, "message")
            if isinstance(choice, litellm.Choices)
            else None
        )
        if holder is None:
            return
        content: Final = stream_item_field(holder, "content")
        if isinstance(content, str):
            if content:
                self.texts_by_choice[index] = self.texts_by_choice.get(index, "") + content
            if keys_content:
                self._add_content_text((index, None), content)
        elif isinstance(content, list) and keys_content:
            for position, item in enumerate(cast("list[object]", content)):  # cast-ok: checked just above
                text = stream_item_field(item, "text")
                if isinstance(text, str) and text:
                    self._add_content_text((index, position), text)

    def _add_content_text(self, key: tuple[int, int | None], text: str) -> None:
        self.texts_by_content[key] = self.texts_by_content.get(key, "") + text

    def _fold_tool_calls(self, choice: object, *, index: int) -> None:
        for call in _streamed_delta_tool_calls(stream_item_field(choice, "delta")):
            self.carries_tool_calls = True
            key = (index, cast(int, stream_item_field(call, "index") or 0))  # cast-ok: a call index is an int
            arguments = stream_item_field(stream_item_field(call, "function"), "arguments")
            self.arguments[key] = self.arguments.get(key, "") + (arguments if isinstance(arguments, str) else "")
            call_id = stream_item_field(call, "id")
            if isinstance(call_id, str) and call_id:
                self.call_ids[key] = call_id


class OpenAIChatCompletionsHandler(BaseTranslation):
    """
    Handler for processing OpenAI chat completions messages with guardrails.

    This class provides methods to:
    1. Process input messages (pre-call hook)
    2. Process output responses (post-call hook)

    Methods can be overridden to customize behavior for different message formats.
    """

    delivers_ended_stream_rewrites = True
    assembles_streamed_response = True

    def __init__(self) -> None:
        super().__init__()
        self._folds: Final[dict[int, _StreamFold]] = {}  # mutable-ok: one fold per chunk list this handler has read

    def get_structured_messages(
        self, data: Mapping[str, object], *, keep_tool_errors: bool = False
    ) -> list[AllMessageValues] | None:
        """
        Convert chat completions request data to OpenAI-spec structured messages.

        Messages are already in OpenAI format, so this is a simple extraction.
        """
        messages: Final = data.get("messages")
        if messages is None:
            return None
        return cast(list[AllMessageValues], messages)

    async def process_input_messages(
        self,
        data: dict,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> dict[str, object]:
        """
        Process input messages by applying guardrails to text content.
        """
        messages: Final = data.get("messages")
        if messages is None:
            return data

        skip_system: Final = effective_skip_system_message_for_guardrail(guardrail_to_apply)
        skip_tool: Final = effective_skip_tool_message_for_guardrail(guardrail_to_apply)
        scan_only_tool_results: Final = effective_scan_only_tool_results_for_guardrail(guardrail_to_apply)
        include_tool_calls: Final = tool_calls_in_guardrail_scope(guardrail_to_apply)

        texts_to_check: Final[list[str]] = []
        images_to_check: Final[list[str]] = []
        tool_calls_to_check: Final[list[ChatCompletionToolParam]] = []
        text_task_mappings: Final[list[MessageTextSlot]] = []
        tool_call_task_mappings: Final[list[tuple[int, int]]] = []

        # Step 1: Extract all text content, images, and tool calls
        for msg_idx, message in enumerate(messages):
            self._extract_inputs(
                message=message,
                msg_idx=msg_idx,
                texts_to_check=texts_to_check,
                images_to_check=images_to_check,
                tool_calls_to_check=tool_calls_to_check,
                text_task_mappings=text_task_mappings,
                tool_call_task_mappings=tool_call_task_mappings,
                skip_system_message=skip_system,
                skip_tool_message=skip_tool,
                scan_only_tool_results=scan_only_tool_results,
                include_tool_calls=include_tool_calls,
            )

        structured_messages: Final = self.get_structured_messages(data)
        server_tool_call_tasks: Final = tuple(
            _input_server_tool_call_tasks(
                structured_messages or [],
                skip_system_message=skip_system,
                skip_tool_message=skip_tool,
                scan_only_tool_results=not include_tool_calls,
            )
        )
        legacy_function_call_tasks: Final = (
            _legacy_function_call_tasks(cast("Iterable[object]", messages))  # cast-ok: request messages arrive untyped
            if effective_scan_tool_calls_as_text_for_guardrail(guardrail_to_apply)
            else ()
        )
        tool_calls_with_server_calls: Final = [
            *tool_calls_to_check,
            *(_server_tool_call_input(call) for _, call in server_tool_call_tasks),
            *(call for _, call in legacy_function_call_tasks),
        ]

        # Step 2: Apply guardrail to all texts and tool calls in batch
        if texts_to_check or tool_calls_with_server_calls:
            inputs: Final = GenericGuardrailAPIInputs(texts=texts_to_check)
            if images_to_check:
                inputs["images"] = images_to_check
            if tool_calls_with_server_calls:
                inputs["tool_calls"] = tool_calls_with_server_calls
            scoped_message_indices: Final = scoped_structured_message_indices(
                structured_messages or [],
                scan_only_tool_results=scan_only_tool_results,
                skip_system=skip_system,
                skip_tool=skip_tool,
            )
            if structured_messages:
                inputs["structured_messages"] = [structured_messages[index] for index in scoped_message_indices]
            # Pass tools (function definitions) to the guardrail
            tools: Final = data.get("tools")
            if isinstance(tools, list) and tools and not scan_only_tool_results:
                inputs["tools"] = tools
            # Include model information if available
            model: Final = data.get("model")
            if model:
                inputs["model"] = model

            original_structured_messages: Final = inputs.get("structured_messages")
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=data,
                input_type="request",
                logging_obj=litellm_logging_obj,
            )

            guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
            returned_tool_calls: Final = guardrailed_inputs.get("tool_calls")
            guardrailed_tool_calls: Final = returned_tool_calls or []
            guardrailed_tools: Final = guardrailed_inputs.get("tools")
            if guardrailed_tools is not None:
                data["tools"] = (
                    merge_returned_tools_into_request_tools(
                        request_tools=tools,
                        returned_tools=guardrailed_tools,
                        tool_name=openai_tool_name,
                    )
                    if scan_only_tool_results
                    else guardrailed_tools
                )

            guardrailed_structured_messages: Final = guardrailed_inputs.get("structured_messages")
            if (
                guardrailed_structured_messages is not None
                and guardrailed_structured_messages is not original_structured_messages
            ):
                data["messages"] = (
                    guardrailed_structured_messages
                    if guardrail_to_apply.structured_messages_cover_full_request()
                    else merge_guardrailed_scoped_messages(
                        full_messages=structured_messages or [],
                        scoped_indices=scoped_message_indices,
                        guardrailed_scoped=guardrailed_structured_messages,
                    )
                )
            else:
                # Step 3: Map guardrail responses back to original message structure
                if guardrailed_texts and texts_to_check:
                    if len(guardrailed_texts) != len(text_task_mappings):
                        raise unappliable_request_rewrite(guardrail_to_apply.guardrail_name)
                    await self._apply_guardrail_responses_to_input_texts(
                        messages=messages,
                        responses=guardrailed_texts,
                        task_mappings=text_task_mappings,
                    )

                # Step 4: Apply guardrailed tool calls back to messages
                has_server_or_legacy_calls: Final = bool(server_tool_call_tasks or legacy_function_call_tasks)
                if (
                    has_server_or_legacy_calls
                    and returned_tool_calls is not None
                    and len(returned_tool_calls) != len(tool_calls_with_server_calls)
                ):
                    raise unappliable_request_rewrite(guardrail_to_apply.guardrail_name)
                if guardrailed_tool_calls:
                    await self._apply_guardrail_responses_to_input_tool_calls(
                        messages=messages,
                        tool_calls=guardrailed_tool_calls,
                        task_mappings=tool_call_task_mappings,
                    )
                if len(guardrailed_tool_calls) == len(tool_calls_with_server_calls):
                    self._apply_guardrail_responses_to_input_server_tool_calls(
                        messages=structured_messages or [],
                        guardrailed_tool_calls=guardrailed_tool_calls[len(tool_calls_to_check) :],
                        task_mappings=tuple(mapping for mapping, _ in server_tool_call_tasks),
                    )
                    _write_back_legacy_function_calls(
                        messages=cast("Sequence[object]", messages),  # cast-ok: request messages arrive untyped
                        legacy_function_call_tasks=legacy_function_call_tasks,
                        guardrailed_tool_calls=guardrailed_tool_calls[
                            len(tool_calls_with_server_calls) - len(legacy_function_call_tasks) :
                        ],
                        guardrail_to_apply=guardrail_to_apply,
                    )

        elif (
            not images_to_check
            and not guardrail_to_apply.records_own_guardrail_information
            and (not_run_reason := self._not_run_reason(messages)) is not None
        ):
            guardrail_to_apply.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=not_run_reason,
                request_data=data,
                guardrail_status="not_run",
            )

        verbose_proxy_logger.debug(
            "OpenAI Chat Completions: Processed input messages: %s",
            data.get("messages"),
        )

        return data

    def _not_run_reason(
        self,
        messages: Sequence[Mapping[str, object]],
    ) -> str | None:
        """Why nothing was scanned, or None when the only unscoped content is images, which this handler never scans."""
        texts: Final[list[str]] = []  # mutable-ok: filled by _extract_inputs
        images: Final[list[str]] = []  # mutable-ok: filled by _extract_inputs
        tool_calls: Final[list[ChatCompletionToolParam]] = []  # mutable-ok: filled by _extract_inputs
        for msg_idx, message in enumerate(messages):
            self._extract_inputs(
                message=message,
                msg_idx=msg_idx,
                texts_to_check=texts,
                images_to_check=images,
                tool_calls_to_check=tool_calls,
                text_task_mappings=[],
                tool_call_task_mappings=[],
            )
        if texts or tool_calls:
            return "no scannable content after message scoping"
        return None if images else "no scannable content"

    def extract_request_tool_names(self, data: Mapping[str, object]) -> list[str]:
        """Extract tool names from OpenAI chat completions request (tools[].function.name, functions[].name,
        and the tools a replayed tool_search_output loads)."""
        names: Final[list[str]] = []
        for tool in list_field(data, "tools"):
            if isinstance(tool, dict) and tool.get("type") == "function":
                fn = tool.get("function")
                if isinstance(fn, dict) and fn.get("name"):
                    names.append(str(fn["name"]))
        for fn in list_field(data, "functions"):
            if isinstance(fn, dict) and fn.get("name"):
                names.append(str(fn["name"]))
        return [*names, *replayed_tool_search_tool_names(data)]

    def _extract_inputs(
        self,
        message: Mapping[str, object],
        msg_idx: int,
        texts_to_check: list[str],
        images_to_check: list[str],
        tool_calls_to_check: list[ChatCompletionToolParam],
        text_task_mappings: list[MessageTextSlot],
        tool_call_task_mappings: list[tuple[int, int]],
        skip_system_message: bool = False,
        skip_tool_message: bool = False,
        scan_only_tool_results: bool = False,
        include_tool_calls: bool = True,
    ) -> None:
        """
        Extract text content, images, and tool calls from a message.

        Override this method to customize text/image/tool call extraction logic.
        """
        role: Final = str(message.get("role") or "").lower()
        text_in_scope: Final = not role_out_of_guardrail_scope(
            role,
            skip_system_message=skip_system_message,
            skip_tool_message=skip_tool_message,
            scan_only_tool_results=scan_only_tool_results,
        )
        tool_calls_in_scope: Final = include_tool_calls and not role_out_of_guardrail_scope(
            role, skip_system_message=skip_system_message, skip_tool_message=skip_tool_message
        )

        content: Final = message.get("content", None) if text_in_scope else None
        if content is not None:
            if isinstance(content, str):
                # Simple string content
                texts_to_check.append(content)
                text_task_mappings.append((msg_idx, None))

            elif isinstance(content, list):
                for content_idx, style in message_speech_styles(message):
                    texts_to_check.append(style)
                    text_task_mappings.append((msg_idx, content_idx, "style"))

                # List content (e.g., multimodal with text and images)
                for content_idx, content_item in enumerate(content):
                    # Extract text
                    text_str = content_item.get("text", None)
                    if text_str is not None:
                        texts_to_check.append(text_str)
                        text_task_mappings.append((msg_idx, int(content_idx)))

                    # Extract images (image_url)
                    if content_item.get("type") == "image_url":
                        image_url = content_item.get("image_url", {})
                        if isinstance(image_url, dict):
                            url = image_url.get("url")
                            if url:
                                images_to_check.append(url)
                        elif isinstance(image_url, str):
                            images_to_check.append(image_url)

        # Extract tool calls (typically in assistant messages)
        tool_calls: Final = message.get("tool_calls", None) if tool_calls_in_scope else None
        if tool_calls is not None and isinstance(tool_calls, list):
            for tool_call_idx, tool_call in enumerate(tool_calls):
                if isinstance(tool_call, dict):
                    # Add the full tool call object to the list
                    tool_calls_to_check.append(cast(ChatCompletionToolParam, tool_call))
                    tool_call_task_mappings.append((msg_idx, int(tool_call_idx)))

    async def _apply_guardrail_responses_to_input_texts(
        self,
        messages: list[dict[str, object]],
        responses: list[str],
        task_mappings: list[MessageTextSlot],
    ) -> None:
        """
        Apply guardrail responses back to input message text content.

        Override this method to customize how text responses are applied.
        """
        for task_idx, guardrail_response in enumerate(responses):
            mapping = task_mappings[task_idx]
            msg_idx = cast(int, mapping[0])
            content_idx_optional = cast(int | None, mapping[1])

            # Handle content
            content = messages[msg_idx].get("content", None)
            if content is None:
                continue

            if isinstance(content, str) and content_idx_optional is None:
                # Replace string content with guardrail response
                messages[msg_idx]["content"] = guardrail_response

            elif isinstance(content, list) and len(mapping) == 3:
                content[mapping[1]]["speech_metadata"] = with_speech_style(
                    messages[msg_idx], mapping[1], guardrail_response
                )

            elif isinstance(content, list) and content_idx_optional is not None:
                # Replace specific text item in list content
                content[content_idx_optional]["text"] = guardrail_response

    async def _apply_guardrail_responses_to_input_tool_calls(
        self,
        messages: Sequence[Mapping[str, object]],
        tool_calls: Sequence[Mapping[str, object]],
        task_mappings: list[tuple[int, int]],
    ) -> None:
        """
        Apply guardrailed tool calls back to input messages.

        The guardrail may have modified the tool_calls list in place,
        so we apply the modified tool calls back to the original messages.

        Override this method to customize how tool call responses are applied.
        """
        for task_idx, (msg_idx, tool_call_idx) in enumerate(task_mappings):
            if task_idx < len(tool_calls):
                guardrailed_tool_call = tool_calls[task_idx]
                message_tool_calls = messages[msg_idx].get("tool_calls", None)
                if message_tool_calls is not None and isinstance(message_tool_calls, list):
                    if tool_call_idx < len(message_tool_calls):
                        # Replace the tool call with the guardrailed version
                        message_tool_calls[tool_call_idx] = guardrailed_tool_call

    @staticmethod
    def _apply_guardrail_responses_to_input_server_tool_calls(
        messages: Sequence[object],
        guardrailed_tool_calls: Sequence[object],
        task_mappings: Sequence[tuple[int, int]],
    ) -> None:
        guardrailed_by_task: Final = MappingProxyType(dict(zip(task_mappings, guardrailed_tool_calls)))
        for msg_idx in sorted(frozenset(msg_idx for msg_idx, _ in task_mappings)):
            write_request_server_tool_calls(
                messages[msg_idx],
                tuple(
                    _rewritten_server_tool_call(server_tool_call, guardrailed_by_task.get((msg_idx, server_idx)))
                    for server_idx, server_tool_call in enumerate(anthropic_server_tool_call_params(messages[msg_idx]))
                ),
            )

    async def process_output_response(
        self,
        response: "ModelResponse",
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,
    ) -> ModelResponse:
        """
        Process output response by applying guardrails to text content.

        Args:
            response: LiteLLM ModelResponse object
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata to pass to guardrails

        Returns:
            Modified response with guardrail applied to content

        Response Format Support:
            - String content: choice.message.content = "text here"
            - List content: choice.message.content = [{"type": "text", "text": "text here"}, ...]
        """

        # Step 0: Check if response has any text content to process
        legacy_function_calls: Final = (
            tuple(call for _, call in _legacy_function_call_tasks(choice.message for choice in response.choices))
            if effective_scan_tool_calls_as_text_for_guardrail(guardrail_to_apply)
            else ()
        )
        if not self._has_text_content(response) and not legacy_function_calls:
            verbose_proxy_logger.warning("OpenAI Chat Completions: No text content in response, skipping guardrail")
            return response

        texts_to_check: Final[list[str]] = []
        images_to_check: Final[list[str]] = []
        tool_calls_to_check: Final[list[dict[str, object]]] = []
        text_task_mappings: Final[list[tuple[int, int | None]]] = []
        tool_call_task_mappings: Final[list[tuple[int, int]]] = []
        # text_task_mappings: Track (choice_index, content_index) for each text
        # content_index is None for string content, int for list content
        # tool_call_task_mappings: Track (choice_index, tool_call_index) for each tool call

        # Step 1: Extract all text content, images, and tool calls from response choices
        for choice_idx, choice in enumerate(response.choices):
            self._extract_output_text_images_and_tool_calls(
                choice=choice,
                choice_idx=choice_idx,
                texts_to_check=texts_to_check,
                images_to_check=images_to_check,
                tool_calls_to_check=tool_calls_to_check,
                text_task_mappings=text_task_mappings,
                tool_call_task_mappings=tool_call_task_mappings,
            )
        server_tool_call_tasks: Final = tuple(_server_tool_call_tasks(response.choices))
        tool_calls_with_server_calls: Final = [
            *tool_calls_to_check,
            *(_server_tool_call_input(call) for _, call in server_tool_call_tasks),
            *legacy_function_calls,
        ]

        # Step 2: Apply guardrail to all texts and tool calls in batch
        if texts_to_check or tool_calls_with_server_calls:
            # Use the real request_data if provided (proxy path), otherwise
            # create a standalone dict (SDK / direct-call path).
            if request_data is None:
                request_data = {"response": response}
            request_data.setdefault("response", response)

            self.merge_user_api_key_metadata_into_request(request_data, user_api_key_dict)

            inputs: Final = GenericGuardrailAPIInputs(texts=texts_to_check)
            if images_to_check:
                inputs["images"] = images_to_check
            if tool_calls_with_server_calls:
                inputs["tool_calls"] = tool_calls_with_server_calls
            # Include model information from the response if available
            if hasattr(response, "model") and response.model:
                inputs["model"] = response.model

            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="response",
                logging_obj=litellm_logging_obj,
            )

            guardrailed_texts: Final = guardrailed_inputs.get("texts", ())
            returned_tool_calls: Final = guardrailed_inputs.get("tool_calls")
            guardrailed_tool_calls: Final[list[dict[str, object]]] = (
                cast(list[dict[str, object]], returned_tool_calls)
                if isinstance(returned_tool_calls, list)
                and len(returned_tool_calls) == len(tool_calls_with_server_calls)
                else tool_calls_with_server_calls
            )

            # Step 3: Map guardrail responses back to original response structure
            if guardrailed_texts and texts_to_check:
                await self._apply_guardrail_responses_to_output_texts(
                    response=response,
                    responses=guardrailed_texts,
                    task_mappings=text_task_mappings,
                )

            # Step 4: Apply guardrailed tool calls back to response
            if guardrailed_tool_calls:
                await self._apply_guardrail_responses_to_output_tool_calls(
                    response=response,
                    tool_calls=guardrailed_tool_calls,
                    task_mappings=tool_call_task_mappings,
                )
                self._apply_guardrail_responses_to_output_server_tool_calls(
                    response=response,
                    guardrailed_tool_calls=guardrailed_tool_calls[len(tool_calls_to_check) :],
                    task_mappings=tuple(mapping for mapping, _ in server_tool_call_tasks),
                )

            for choice in response.choices:
                if attribute_or_none(choice, "logprobs") is not None:
                    choice.logprobs = _without_alternative_tokens(choice.logprobs)

        verbose_proxy_logger.debug(
            "OpenAI Chat Completions: Processed output response: %s", loggable_reply(litellm_logging_obj, response)
        )

        return response

    async def process_output_streaming_response(
        self,
        responses_so_far: list["ModelResponseStream"],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,
        stream_transform_sink: StreamTransformSink | None = None,
        deliver_ended_stream_rewrites: bool = False,
    ) -> list["ModelResponseStream"]:
        """
        Process output streaming responses by applying guardrails to text content.

        Args:
            responses_so_far: List of LiteLLM ModelResponseStream objects
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata to pass to guardrails
            stream_transform_sink: Optional out-parameter for the streaming text
                transformation path. When provided, the guardrail runs over the raw
                accumulated text (``responses_so_far`` is left untouched so it stays
                a correct raw accumulator across rounds) and the guardrailed text
                plus requested holdback are reported per choice on the sink.
            deliver_ended_stream_rewrites: When True and the buffered stream has
                ended, guardrail text rewrites are written back across
                ``responses_so_far`` (full rewritten text in each choice's first
                content-carrying chunk, the rest blanked) instead of discarded.

        Returns:
            The (unmodified) list of responses.

        Response Format Support:
            - String content: choice.message.content = "text here"
            - List content: choice.message.content = [{"type": "text", "text": "text here"}, ...]
        """
        if stream_transform_sink is not None:
            await self._process_streaming_transform(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail_to_apply,
                litellm_logging_obj=litellm_logging_obj,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                sink=stream_transform_sink,
            )
            return responses_so_far

        self._folds.clear()
        return await self._process_streaming_block_only(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=litellm_logging_obj,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            deliver_ended_stream_rewrites=deliver_ended_stream_rewrites,
        )

    async def _process_streaming_block_only(
        self,
        *,
        responses_so_far: list["ModelResponseStream"],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        user_api_key_dict: "UserAPIKeyAuth | None",
        request_data: dict[str, object] | None,
        deliver_ended_stream_rewrites: bool = False,
    ) -> list["ModelResponseStream"]:
        """Block-only streaming path: run the guardrail so an in-flight BLOCK can
        terminate the stream. Text rewrites are not propagated to the client here
        (see ``_process_streaming_transform`` for the incremental_diff path) unless
        ``deliver_ended_stream_rewrites`` opts the ended-stream branch in."""
        has_stream_ended: Final = deliver_ended_stream_rewrites or self._first_choice_has_finished(responses_so_far)

        if has_stream_ended:
            await self._process_ended_stream(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail_to_apply,
                litellm_logging_obj=litellm_logging_obj,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                deliver_ended_stream_rewrites=deliver_ended_stream_rewrites,
            )
            return responses_so_far

        chunks: Final = tuple(chunk for chunk in responses_so_far if isinstance(chunk, ModelResponseStream))
        if not any(self._has_text_content(chunk) for chunk in chunks):
            verbose_proxy_logger.warning(
                "OpenAI Chat Completions: No text content in streaming responses, skipping guardrail"
            )
            return responses_so_far

        # Step 1: Combine all streaming chunks into complete text per choice
        # For streaming, we need to concatenate all delta.content across all chunks
        # Key: (choice_idx, content_idx), Value: combined text
        combined_texts: Final = self._combine_streaming_texts(chunks)

        # Step 2: Create lists for guardrail processing
        texts_to_check: Final[list[str]] = []
        images_to_check: Final[list[str]] = []
        task_mappings: Final[list[tuple[int, int | None]]] = []
        # Track (choice_index, content_index) for each combined text

        for (map_choice_idx, map_content_idx), combined_text in combined_texts.items():
            texts_to_check.append(combined_text)
            task_mappings.append((map_choice_idx, map_content_idx))

        # Step 3: Apply guardrail to all combined texts in batch
        if texts_to_check:
            # Use the real request_data if provided (proxy path), otherwise
            # create a standalone dict (SDK / direct-call path).
            if request_data is None:
                request_data = {"responses": responses_so_far}
                owes_responses = False  # rebind-ok: the standalone dict is ours to keep
            else:
                owes_responses = "responses" not in request_data  # rebind-ok: tracks the key this scan adds
                if owes_responses:
                    request_data["responses"] = responses_so_far

            self.merge_user_api_key_metadata_into_request(request_data, user_api_key_dict)

            inputs: Final = GenericGuardrailAPIInputs(texts=texts_to_check)
            if images_to_check:
                inputs["images"] = images_to_check
            # Include model information from the first response if available
            if responses_so_far and hasattr(responses_so_far[0], "model") and responses_so_far[0].model:
                inputs["model"] = responses_so_far[0].model
            try:
                guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                    inputs=inputs,
                    request_data=request_data,
                    input_type="response",
                    logging_obj=litellm_logging_obj,
                )
            finally:
                if owes_responses:
                    request_data.pop("responses", None)

            guardrailed_texts: Final = guardrailed_inputs.get("texts", ())

            # Step 4: Apply guardrailed text back to all streaming chunks
            # For each choice, replace the combined text across all chunks
            await self._apply_guardrail_responses_to_output_streaming(
                responses=chunks,
                guardrailed_texts=guardrailed_texts,
                task_mappings=task_mappings,
            )

        verbose_proxy_logger.debug(
            "OpenAI Chat Completions: Processed output streaming responses: %s",
            loggable_reply(litellm_logging_obj, responses_so_far),
        )

        return responses_so_far

    async def _process_ended_stream(
        self,
        *,
        responses_so_far: list["ModelResponseStream"],  # mutable-ok: rewrites the caller's buffered chunks in place
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        user_api_key_dict: "UserAPIKeyAuth | None",
        request_data: dict[str, object] | None,  # mutable-ok: same request-payload shape the hooks take
        deliver_ended_stream_rewrites: bool,
    ) -> None:
        """Ended-stream path: rebuild the full response, run the non-streaming
        output guardrail against it, and (when opted in) write any text or
        tool-call rewrite back across the buffered chunks."""
        model_response: Final = self._rebuild_ended_stream_per_choice(responses_so_far, litellm_logging_obj)
        pre_guardrail_texts: Final = self._rewritable_choice_texts(model_response)
        pre_guardrail_tool_calls: Final = self._function_tool_call_shapes(model_response)
        inspection_responses: Final = (
            tuple(
                model_response.model_copy(update=MappingProxyType({"choices": [choice]}))
                for choice in model_response.choices
            )
            if pre_guardrail_tool_calls
            and len(model_response.choices) > 1
            and guardrail_to_apply.inspects_choices_separately()
            else (model_response,)
        )
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        inspection_request_data: Final = request_data if request_data is not None else {}
        missing: Final = object()
        prior_response: Final = inspection_request_data.get("response", missing)
        prior_responses: Final = inspection_request_data.get("responses", missing)
        prior_choice_index: Final = inspection_request_data.get("guardrail_choice_index", missing)
        inspection_request_data.pop("guardrail_choice_index", None)
        undeliverable: UndeliverableStreamRewrite | None = None  # rebind-ok: keeps the first failure
        try:
            for inspection_response in inspection_responses:
                inspection_request_data["response"] = inspection_response
                inspection_request_data["guardrail_choice_index"] = (
                    inspection_response.choices[0].index if len(inspection_response.choices) == 1 else None
                )
                inspection_request_data["responses"] = (
                    [
                        self._narrowed_to_choice(chunk, inspection_response.choices[0].index)
                        for chunk in responses_so_far
                    ]
                    if len(inspection_response.choices) == 1
                    else responses_so_far
                )
                try:
                    await self.process_output_response(
                        response=inspection_response,
                        guardrail_to_apply=guardrail_to_apply,
                        litellm_logging_obj=litellm_logging_obj,
                        user_api_key_dict=user_api_key_dict,
                        request_data=inspection_request_data,
                    )
                except UndeliverableStreamRewrite as exc:
                    if undeliverable is None:
                        undeliverable = exc
        finally:
            if prior_response is missing:
                inspection_request_data.pop("response", None)
            else:
                inspection_request_data["response"] = prior_response
            if prior_responses is missing:
                inspection_request_data.pop("responses", None)
            else:
                inspection_request_data["responses"] = prior_responses
            if prior_choice_index is missing:
                inspection_request_data.pop("guardrail_choice_index", None)
            else:
                inspection_request_data["guardrail_choice_index"] = prior_choice_index
        if undeliverable is not None:
            raise undeliverable
        if not deliver_ended_stream_rewrites:
            return
        await self._write_ended_stream_text_rewrites(
            responses_so_far=responses_so_far,
            guardrailed_response=model_response,
            pre_guardrail_texts=pre_guardrail_texts,
        )
        self._write_ended_stream_tool_call_rewrites(
            responses_so_far=responses_so_far,
            guardrailed_response=model_response,
            pre_guardrail_tool_calls=pre_guardrail_tool_calls,
            guardrail_name=guardrail_to_apply.guardrail_name or "unknown",
        )
        self._write_ended_stream_server_tool_call_rewrites(
            responses_so_far=responses_so_far,
            guardrailed_response=model_response,
        )

    @staticmethod
    def _streamed_argument_fragments(
        responses_so_far: Sequence["ModelResponseStream"],
    ) -> Iterator[tuple[tuple[int, int], str]]:
        for chunk in responses_so_far:
            for choice in chunk.choices:
                for call in choice.delta.tool_calls or ():
                    arguments = getattr(getattr(call, "function", None), "arguments", None)
                    yield (choice.index, call.index or 0), arguments if isinstance(arguments, str) else ""

    @staticmethod
    def _parses_as_json(arguments: str) -> bool:
        if not arguments:
            return False
        try:
            json.loads(arguments)
        except ValueError:
            return False
        return True

    @staticmethod
    def _joined_streamed_arguments(
        responses_so_far: Sequence["ModelResponseStream"],
    ) -> Mapping[tuple[int, int], str]:
        """The argument text streamed so far per (choice index, tool call index).

        Grouped in one pass. Rescanning every fragment once per distinct call made a sampled
        round cost the number of calls times the length of the stream, which at n=2 grows with
        the square of the streamed arguments.
        """
        fragments: Final = sorted(
            OpenAIChatCompletionsHandler._streamed_argument_fragments(responses_so_far),
            key=lambda fragment: fragment[0],
        )
        return MappingProxyType(
            {call: "".join(text for _, text in group) for call, group in groupby(fragments, key=lambda f: f[0])}
        )

    @staticmethod
    def _streamed_call_ids(responses_so_far: Sequence["ModelResponseStream"]) -> Mapping[tuple[int, int], str]:
        """The id each (choice index, tool call index) announced itself with."""
        choices: Final = chain.from_iterable(chunk.choices for chunk in responses_so_far)
        calls: Final = chain.from_iterable(
            ((choice.index, call) for call in choice.delta.tool_calls or ()) for choice in choices
        )
        return MappingProxyType({(index, call.index or 0): call.id for index, call in calls if call.id})

    @staticmethod
    def _choice_without(choice: "Choices", unfinished: frozenset[tuple[int, str]]) -> "Choices":
        kept: Final = [call for call in choice.message.tool_calls or () if (choice.index, call.id) not in unfinished]
        message: Final = choice.message.model_copy(update=MappingProxyType({"tool_calls": kept or None}))
        return choice.model_copy(update=MappingProxyType({"message": message}))

    @staticmethod
    def _without_unfinished_tool_calls(
        assembled: "ModelResponse", responses_so_far: Sequence["ModelResponseStream"]
    ) -> "ModelResponse":
        """Copy of the rebuilt response without the calls still in flight when the stream ended.

        Rebuilding gives a call that never streamed complete arguments an empty JSON object, which
        reads to a guardrail as a real call taking no arguments rather than an unfinished one. The
        calls are matched by the choice they belong to and the id they announced, since the rebuilt
        order need not follow the order the stream gave them, and providers number tool calls per
        choice, so the same id on another choice is another call.
        """
        joined: Final = OpenAIChatCompletionsHandler._joined_streamed_arguments(responses_so_far)
        unfinished: Final = frozenset(
            (key[0], call_id)
            for key, call_id in OpenAIChatCompletionsHandler._streamed_call_ids(responses_so_far).items()
            if not OpenAIChatCompletionsHandler._parses_as_json(joined.get(key, ""))
        )
        if not unfinished:
            return assembled
        pruned: Final = [
            OpenAIChatCompletionsHandler._choice_without(choice, unfinished) for choice in assembled.choices
        ]
        return assembled.model_copy(update=MappingProxyType({"choices": pruned}))

    @staticmethod
    def _rebuild_ended_stream_per_choice(
        responses_so_far: Sequence["ModelResponseStream"],
        litellm_logging_obj: "LiteLLMLoggingObj | None",
    ) -> "ModelResponse":
        choice_indices: Final = tuple(
            sorted(frozenset(choice.index for response in responses_so_far for choice in response.choices))
        )
        rebuilt_by_index: Final = tuple(
            (
                index,
                cast(
                    ModelResponse,
                    stream_chunk_builder(
                        chunks=[
                            OpenAIChatCompletionsHandler._narrowed_to_choice(response, index)
                            for response in responses_so_far
                        ],
                        logging_obj=litellm_logging_obj,
                    ),
                ),
            )
            for index in choice_indices
        )
        if not rebuilt_by_index:
            whole: Final = stream_chunk_builder(chunks=list(responses_so_far), logging_obj=litellm_logging_obj)
            return cast(ModelResponse, whole) if whole is not None else ModelResponse(choices=[])
        (_, base_response), *_ = rebuilt_by_index
        stitched_choices: Final = [
            rebuilt.choices[0].model_copy(update=MappingProxyType({"index": index}))
            for index, rebuilt in rebuilt_by_index
        ]
        return base_response.model_copy(update=MappingProxyType({"choices": stitched_choices}))

    @staticmethod
    def _narrowed_to_choice(response: "ModelResponseStream", index: int) -> "ModelResponseStream":
        narrowed: Final = [choice for choice in response.choices if choice.index == index]
        return response.model_copy(update=MappingProxyType({"choices": narrowed}))

    def build_stream_error_items(
        self,
        exc: "HTTPException",
        responses_so_far: Sequence[object] | None = None,
    ) -> Sequence[bytes] | None:
        import json

        from litellm.proxy.common_request_processing import sse_error_payload

        _, error_obj = sse_error_payload(exc)
        return (f'data: {{"error": {json.dumps(error_obj)}}}\n\n'.encode(),)

    def _folded(self, responses_so_far: Sequence[object]) -> "_StreamFold":
        """The fold for these chunks, advanced over the ones that arrived since the last round.

        Kept per chunk list, so the rounds of one stream share a fold while a list this handler
        has not folded before starts a new one. A path that rewrites chunks in place drops the
        folds first, since a fold only describes the chunks as it read them.
        """
        cached: Final = self._folds.get(id(responses_so_far))
        if cached is not None and cached.source is responses_so_far:
            return cached.advance()
        if len(self._folds) >= _MAX_FOLDS:
            self._folds.clear()
        fresh: Final = _StreamFold(responses_so_far).advance()
        self._folds[id(responses_so_far)] = fresh
        return fresh

    @staticmethod
    def _arguments_are_complete(arguments: Mapping[tuple[int, int], str]) -> bool:
        """Whether every tool call the stream announced now carries arguments that parse."""
        if not arguments:
            return False
        return all(OpenAIChatCompletionsHandler._parses_as_json(text) for text in arguments.values())

    @staticmethod
    def _accumulate_string_content_by_choice_index(
        responses_so_far: list["ModelResponseStream"],
    ) -> dict[int, str]:
        """Accumulate raw string ``delta.content`` per choice, keyed by
        ``StreamingChoices.index`` (not enumerate position, which collapses to 0
        when each chunk carries a single non-zero-indexed choice for ``n > 1``).

        Only string content participates; list-of-blocks content is out of scope
        for the incremental transform path. Reads ``responses_so_far`` without
        mutating it so it stays a correct raw accumulator across rounds.
        """
        accumulated: Final[dict[int, str]] = {}
        for response in responses_so_far:
            for choice in response.choices:
                if isinstance(choice, litellm.StreamingChoices):
                    content = choice.delta.content
                elif isinstance(choice, litellm.Choices):
                    content = choice.message.content
                else:
                    continue
                if isinstance(content, str) and content:
                    idx = getattr(choice, "index", 0) or 0
                    accumulated[idx] = accumulated.get(idx, "") + content
        return accumulated

    async def _process_streaming_transform(
        self,
        *,
        responses_so_far: list["ModelResponseStream"],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        user_api_key_dict: "UserAPIKeyAuth | None",
        request_data: dict[str, object] | None,
        sink: StreamTransformSink,
        inspecting_one_choice: bool = False,
    ) -> None:
        """Run the guardrail over the raw accumulated text and report the
        guardrailed text plus requested holdback per choice on ``sink``.

        Unlike the block-only path this never mutates ``responses_so_far``: it
        re-derives the raw accumulated text every round (so a rewrite guardrail
        always sees consistent input) and hands the result back out of band.
        """
        fold: Final = self._folded(responses_so_far)
        raw_by_index: Final = fold.texts_by_choice
        if not raw_by_index:
            sink.record(MappingProxyType({}), MappingProxyType({}))
            return

        # Fix #2 — sort by StreamingChoices.index so an n>1 stream that emits
        # choice 1 before choice 0 still hands the guardrail texts in a
        # deterministic index order. Without this, the guardrail's returned
        # texts (aligned to the input order it received) would map back to the
        # wrong choice indices when we rebuild the sink dicts by
        # ``enumerate(indices)``.
        indices: Final = sorted(raw_by_index.keys())
        texts_to_check: Final = [raw_by_index[i] for i in indices]

        resolved_request_data: Final[dict[str, object]] = (
            request_data if request_data is not None else {"responses": responses_so_far}
        )
        missing: Final = object()
        prior_response: Final = resolved_request_data.get("response", missing)
        prior_responses: Final = resolved_request_data.get("responses", missing)
        prior_choice_index: Final = resolved_request_data.get("guardrail_choice_index", missing)
        resolved_request_data.pop("guardrail_choice_index", None)
        if len(indices) == 1:
            resolved_request_data["guardrail_choice_index"] = indices[0]
        if "responses" not in resolved_request_data:
            resolved_request_data["responses"] = responses_so_far
        self.merge_user_api_key_metadata_into_request(resolved_request_data, user_api_key_dict)
        try:
            inputs: Final = GenericGuardrailAPIInputs(texts=texts_to_check)
            stream_ended: Final = fold.ended
            inspects_tool_calls: Final = (inspecting_one_choice or len(fold.choices) > 1) and fold.carries_tool_calls
            if inspects_tool_calls:
                tool_arguments_complete: Final = self._arguments_are_complete(fold.arguments)
                assembled, inspected = self._ended_stream_views(
                    responses_so_far,
                    litellm_logging_obj,
                    stream_ended=stream_ended,
                    tool_arguments_complete=tool_arguments_complete,
                )
                if inspected is not None:
                    resolved_request_data["response"] = inspected
                if (
                    inspected is not None
                    and len(inspected.choices) > 1
                    and guardrail_to_apply.inspects_choices_separately()
                ):
                    await self._transform_each_choice_apart(
                        responses_so_far=responses_so_far,
                        guardrail_to_apply=guardrail_to_apply,
                        litellm_logging_obj=litellm_logging_obj,
                        user_api_key_dict=user_api_key_dict,
                        request_data=resolved_request_data,
                        sink=sink,
                        inspected=inspected,
                        assembled=assembled,
                    )
                    return
                if assembled is not None and tool_arguments_complete:
                    inputs["tool_calls"] = self._assembled_tool_call_chunks(assembled)
            if responses_so_far and getattr(responses_so_far[0], "model", None):
                inputs["model"] = responses_so_far[0].model
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=resolved_request_data,
                input_type="response",
                logging_obj=litellm_logging_obj,
            )

            returned_texts: Final = self._texts_the_guardrail_returned(guardrailed_inputs.get("texts"), texts_to_check)

            holdback: Final = guardrailed_inputs.get("stream_holdback_chars") or ()
            transformed_texts: Final = MappingProxyType(
                {idx: returned_texts[i] for i, idx in enumerate(indices) if i < len(returned_texts)}
            )
            transformed_holdback: Final = MappingProxyType(
                {
                    indices[i]: coerce_stream_holdback_value(holdback[i])
                    for i in range(len(indices))
                    if i < len(holdback)
                }
            )
            sink.record(transformed_texts, transformed_holdback)
        finally:
            self._restore_inspection_keys(
                resolved_request_data,
                (
                    ("response", prior_response),
                    ("responses", prior_responses),
                    ("guardrail_choice_index", prior_choice_index),
                ),
                missing,
            )

    @staticmethod
    def _texts_the_guardrail_returned(returned: "Sequence[str] | None", texts_to_check: Sequence[str]) -> Sequence[str]:
        """The texts to write back: the raw ones when the guardrail changed nothing.

        A list shorter than the input breaks the guardrail's contract, so the choices it leaves
        unmatched are withheld by the caller rather than delivered raw.
        """
        if returned is None:
            return texts_to_check
        if len(returned) < len(texts_to_check):
            verbose_proxy_logger.warning(
                "OpenAI Chat Completions: guardrail returned %s transformed texts for %s inputs on the "
                "streaming transform path; withholding the unmatched choices to fail closed.",
                len(returned),
                len(texts_to_check),
            )
        return returned

    @staticmethod
    def _restore_inspection_keys(
        request_data: dict[str, object],  # mutable-ok: puts back the keys on the caller's own request body
        priors: Sequence[tuple[str, object]],
        missing: object,
    ) -> None:
        for key, prior in priors:
            if prior is missing:
                request_data.pop(key, None)
            else:
                request_data[key] = prior

    def _assembled_tool_call_chunks(
        self, assembled: "ModelResponse"
    ) -> list[ChatCompletionToolCallChunk]:  # mutable-ok: the guardrail inputs mapping takes this list
        tool_calls: Final = chain.from_iterable(choice.message.tool_calls or () for choice in assembled.choices)
        return TypeAdapter(list[ChatCompletionToolCallChunk]).validate_python(
            tuple(
                MappingProxyType({"index": index, **converted})
                for index, tool_call in enumerate(tool_calls)
                if (converted := self._convert_tool_call_to_dict(tool_call)) is not None
            )
        )

    def _ended_stream_views(
        self,
        responses_so_far: Sequence["ModelResponseStream"],
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        *,
        stream_ended: bool,
        tool_arguments_complete: bool,
    ) -> tuple["ModelResponse | None", "ModelResponse | None"]:
        """The rebuilt response and the view of it a guardrail may read, or a pair of None.

        A stream that has neither ended nor finished its arguments is rebuilt from nothing, and
        one whose arguments are still arriving is read without the calls that are incomplete.
        """
        if not stream_ended and not tool_arguments_complete:
            return None, None
        assembled: Final = self._rebuild_ended_stream_per_choice(responses_so_far, litellm_logging_obj)
        if tool_arguments_complete:
            return assembled, assembled
        return assembled, self._without_unfinished_tool_calls(assembled, responses_so_far)

    async def _transform_each_choice_apart(
        self,
        *,
        responses_so_far: Sequence["ModelResponseStream"],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        user_api_key_dict: "UserAPIKeyAuth | None",
        request_data: dict[str, object],  # mutable-ok: labels each round on the caller's own request body
        sink: StreamTransformSink,
        inspected: "ModelResponse",
        assembled: "ModelResponse | None",
    ) -> None:
        """Run one transform round per choice and report every choice's result together on ``sink``.

        The first undeliverable rewrite is raised only once every choice has been inspected, so a
        request that pairs a redactable choice with a prohibited one still has both of them read.
        """
        choice_rounds: Final = tuple(
            (
                choice,
                StreamTransformSink(),
                [self._narrowed_to_choice(chunk, choice.index) for chunk in responses_so_far],
            )
            for choice in inspected.choices
        )
        from litellm.proxy.policy_engine.pipeline_executor import (
            UndeliverableStreamRewrite,
        )

        transform_undeliverable: UndeliverableStreamRewrite | None = None  # rebind-ok: first failure
        try:
            for choice, choice_sink, choice_chunks in choice_rounds:
                request_data["response"] = inspected.model_copy(update=MappingProxyType({"choices": [choice]}))
                request_data["responses"] = choice_chunks
                request_data["guardrail_choice_index"] = choice.index
                try:
                    await self._process_streaming_transform(
                        responses_so_far=choice_chunks,
                        guardrail_to_apply=guardrail_to_apply,
                        litellm_logging_obj=litellm_logging_obj,
                        user_api_key_dict=user_api_key_dict,
                        request_data=request_data,
                        sink=choice_sink,
                        inspecting_one_choice=True,
                    )
                except UndeliverableStreamRewrite as exc:
                    if transform_undeliverable is None:
                        transform_undeliverable = exc
        finally:
            request_data["response"] = assembled
            request_data["responses"] = responses_so_far
            request_data.pop("guardrail_choice_index", None)
        if transform_undeliverable is not None:
            raise transform_undeliverable
        merged_texts: Final = MappingProxyType(
            dict(
                chain.from_iterable(choice_sink.mutated_text_per_choice.items() for _, choice_sink, _ in choice_rounds)
            )
        )
        merged_holdback: Final = MappingProxyType(
            dict(chain.from_iterable(choice_sink.holdback_per_choice.items() for _, choice_sink, _ in choice_rounds))
        )
        sink.record(merged_texts, merged_holdback)

    def get_streaming_scan_key(self, responses_so_far: Sequence[object]) -> StreamingScanKey | None:
        fold: Final = self._folded(responses_so_far)
        stream_ended: Final = fold.ended
        return StreamingScanKey(
            texts=tuple(fold.texts_by_content.values()),
            tool_calls=self._streamed_tool_call_fingerprints(responses_so_far) if stream_ended else (),
            stream_ended=stream_ended,
            tool_calls_in_flight=fold.carries_tool_calls and not stream_ended,
        )

    def released_stream_as_ended(self, responses_so_far: Sequence[object]) -> tuple[object, ...]:
        released_key: Final = self.get_streaming_scan_key(responses_so_far)
        if released_key is None or not released_key.tool_calls_in_flight:
            return tuple(responses_so_far)
        terminator: Final = ModelResponseStream(
            choices=[
                StreamingChoices(index=index, delta=Delta(), finish_reason="tool_calls")
                for index in _choice_indices_with_tool_calls(responses_so_far)
            ]
        )
        return (*responses_so_far, terminator)

    @staticmethod
    def _streamed_tool_call_fingerprints(responses_so_far: Sequence[object]) -> tuple[str, ...]:
        return tuple(
            stream_item_fingerprint(tool_call)
            for chunk in responses_so_far
            for choice in _stream_chunk_choices(chunk)
            for tool_call in _streamed_delta_tool_calls(stream_item_field(choice, "delta"))
        )

    @staticmethod
    def _first_choice_has_finished(responses_so_far: Sequence[object]) -> bool:
        first_choices: Final = tuple(
            choices[0] for choices in (_stream_chunk_choices(chunk) for chunk in responses_so_far) if choices
        )
        return any(stream_item_field(choice, "finish_reason") is not None for choice in first_choices)

    def _combine_streaming_texts(
        self, responses_so_far: Sequence["ModelResponseStream"]
    ) -> dict[tuple[int, int | None], str]:
        """
        Combine all streaming chunks into complete text per choice.

        For streaming, we need to concatenate all delta.content across all chunks.

        Args:
            responses_so_far: List of LiteLLM ModelResponseStream objects

        Returns:
            Dict mapping (choice_idx, content_idx) to combined text string
        """
        combined_texts: Final[dict[tuple[int, int | None], str]] = {}

        for response in responses_so_far:
            for choice in response.choices:
                if isinstance(choice, litellm.StreamingChoices):
                    content = choice.delta.content
                elif isinstance(choice, litellm.Choices):
                    content = choice.message.content
                else:
                    continue

                if (refusal := choice_refusal(choice)) is not None:
                    refusal_key: tuple[int, int | None] = (choice.index, _REFUSAL_CONTENT_POSITION)
                    combined_texts[refusal_key] = combined_texts.get(refusal_key, "") + refusal

                if (preamble := _choice_json_mode_preamble_text(choice)) is not None:
                    preamble_key: tuple[int, int | None] = (choice.index, _JSON_MODE_PREAMBLE_TEXT_POSITION)
                    combined_texts[preamble_key] = combined_texts.get(preamble_key, "") + preamble

                if content is None:
                    continue

                if isinstance(content, str):
                    # String content - accumulate for this choice
                    str_key: tuple[int, int | None] = (choice.index, None)
                    if str_key not in combined_texts:
                        combined_texts[str_key] = ""
                    combined_texts[str_key] += content

                elif isinstance(content, list):
                    # List content - accumulate for each content item
                    for content_idx, content_item in enumerate(content):
                        text_str = content_item.get("text")
                        if text_str:
                            list_key: tuple[int, int | None] = (
                                choice.index,
                                content_idx,
                            )
                            if list_key not in combined_texts:
                                combined_texts[list_key] = ""
                            combined_texts[list_key] += text_str

        return combined_texts

    def _has_text_content(self, response: Union["ModelResponse", "ModelResponseStream"]) -> bool:
        """
        Check if response has any text content or tool calls to process.

        Override this method to customize text content detection.
        """
        if isinstance(response, ModelResponse):
            return any(
                _choice_has_content_to_scan(choice) for choice in response.choices if isinstance(choice, Choices)
            )
        return any(
            _choice_has_content_to_scan(choice) for choice in response.choices if isinstance(choice, StreamingChoices)
        )

    def _extract_output_text_images_and_tool_calls(
        self,
        choice: Choices | StreamingChoices,
        choice_idx: int,
        texts_to_check: list[str],
        images_to_check: list[str],
        tool_calls_to_check: list[dict[str, object]],
        text_task_mappings: list[tuple[int, int | None]],
        tool_call_task_mappings: list[tuple[int, int]],
    ) -> None:
        """
        Extract text content, images, and tool calls from a response choice.

        Override this method to customize text/image/tool call extraction logic.
        """
        verbose_proxy_logger.debug("OpenAI Chat Completions: Processing choice: %s", choice)

        # Determine content source and tool calls based on choice type
        content = None
        tool_calls: Sequence[object] | None = None
        if isinstance(choice, litellm.Choices):
            content = choice.message.content
            tool_calls = choice.message.tool_calls
        elif isinstance(choice, litellm.StreamingChoices):
            content = choice.delta.content
            tool_calls = choice.delta.tool_calls
        else:
            # Unknown choice type, skip processing
            return

        # Process content if it exists
        if content and isinstance(content, str):
            # Simple string content
            texts_to_check.append(content)
            text_task_mappings.append((choice_idx, None))

        elif content and isinstance(content, list):
            # List content (e.g., multimodal response)
            for content_idx, content_item in enumerate(content):
                # Extract text
                content_text = content_item.get("text")
                if isinstance(content_text, str) and content_text:
                    texts_to_check.append(content_text)
                    text_task_mappings.append((choice_idx, int(content_idx)))

                # Extract images
                if content_item.get("type") == "image_url":
                    image_url = content_item.get("image_url", {})
                    if isinstance(image_url, dict):
                        url = image_url.get("url")
                        if url:
                            images_to_check.append(url)

        refusal: Final = choice_refusal(choice)
        if refusal is not None:
            texts_to_check.append(refusal)
            text_task_mappings.append((choice_idx, _REFUSAL_CONTENT_POSITION))

        preamble: Final = _choice_json_mode_preamble_text(choice)
        if preamble is not None:
            texts_to_check.append(preamble)
            text_task_mappings.append((choice_idx, _JSON_MODE_PREAMBLE_TEXT_POSITION))

        # Process tool calls if they exist
        if tool_calls is not None and isinstance(tool_calls, list):
            for tool_call_idx, tool_call in enumerate(tool_calls):
                # Convert tool call to dict format for guardrail processing
                tool_call_dict = self._convert_tool_call_to_dict(tool_call)
                if tool_call_dict:
                    tool_calls_to_check.append(tool_call_dict)
                    tool_call_task_mappings.append((choice_idx, int(tool_call_idx)))

    def _convert_tool_call_to_dict(self, tool_call: object) -> dict[str, object] | None:
        """
        Convert a tool call object to dictionary format.

        Tool calls can be either dict or object depending on the type.
        """
        if isinstance(tool_call, dict):
            return tool_call
        elif hasattr(tool_call, "id") and hasattr(tool_call, "function"):
            # Convert object to dict
            function: Final[object] = getattr(tool_call, "function", None)
            function_dict: Final[Mapping[str, object]] = {
                key: getattr(function, key, None) for key in ("name", "arguments") if hasattr(function, key)
            }

            return {
                "id": getattr(tool_call, "id", None),
                "type": getattr(tool_call, "type", "function"),
                "function": function_dict,
            }
        return None

    async def _apply_guardrail_responses_to_output_texts(
        self,
        response: "ModelResponse",
        responses: list[str],
        task_mappings: list[tuple[int, int | None]],
    ) -> None:
        """
        Apply guardrail text responses back to output response.

        Override this method to customize how text responses are applied.
        """
        for task_idx, guardrail_response in enumerate(responses):
            mapping = task_mappings[task_idx]
            choice_idx = cast(int, mapping[0])
            content_idx_optional = cast(int | None, mapping[1])

            choice = cast(Choices, response.choices[choice_idx])

            if (
                attribute_or_none(choice, "logprobs") is not None
                and _mapped_text(choice, content_idx_optional) != guardrail_response
            ):
                choice.logprobs = None

            if content_idx_optional == _REFUSAL_CONTENT_POSITION:
                _write_choice_refusal(choice, guardrail_response)
                continue

            if content_idx_optional == _JSON_MODE_PREAMBLE_TEXT_POSITION:
                _write_choice_json_mode_preamble_text(choice, guardrail_response)
                continue

            # Handle content
            content = choice.message.content
            if content is None:
                continue

            if isinstance(content, str) and content_idx_optional is None:
                # Replace string content with guardrail response
                choice.message.content = guardrail_response

            elif isinstance(content, list) and content_idx_optional is not None:
                # Replace specific text item in list content
                content[content_idx_optional]["text"] = guardrail_response

    async def _apply_guardrail_responses_to_output_tool_calls(
        self,
        response: "ModelResponse",
        tool_calls: list[dict[str, Any]],
        task_mappings: list[tuple[int, int]],
    ) -> None:
        """
        Apply guardrailed tool calls back to the output response.

        The guardrail may return updated tool calls (either mutated in place or as
        a new list), so we apply the provided tool calls back to the original
        response.

        Override this method to customize how tool call responses are applied.
        """
        for task_idx, (choice_idx, tool_call_idx) in enumerate(task_mappings):
            if task_idx < len(tool_calls):
                guardrailed_tool_call = tool_calls[task_idx]
                choice = cast(Choices, response.choices[choice_idx])
                choice_tool_calls = choice.message.tool_calls

                if choice_tool_calls is not None and isinstance(choice_tool_calls, list):
                    if tool_call_idx < len(choice_tool_calls):
                        # Update the tool call with guardrailed version
                        existing_tool_call = choice_tool_calls[tool_call_idx]
                        # Update object attributes (output responses always have typed objects)
                        if "function" in guardrailed_tool_call:
                            func_dict = guardrailed_tool_call["function"]
                            if "arguments" in func_dict:
                                existing_tool_call.function.arguments = func_dict["arguments"]
                            if "name" in func_dict:
                                existing_tool_call.function.name = func_dict["name"]

    @staticmethod
    def _apply_guardrail_responses_to_output_server_tool_calls(
        response: "ModelResponse",
        guardrailed_tool_calls: Sequence[object],
        task_mappings: Sequence[tuple[int, int]],
    ) -> None:
        guardrailed_by_task: Final = MappingProxyType(dict(zip(task_mappings, guardrailed_tool_calls)))
        for choice_idx, choice in enumerate(response.choices):
            write_anthropic_server_tool_calls(
                choice.message,
                tuple(
                    _rewritten_server_tool_call(server_tool_call, guardrailed_by_task.get((choice_idx, server_idx)))
                    for server_idx, server_tool_call in enumerate(anthropic_server_tool_call_params(choice.message))
                ),
            )

    @staticmethod
    def _rewritable_choice_texts(response: "ModelResponse") -> Mapping[tuple[int, int | None], str]:
        return MappingProxyType(
            dict(chain.from_iterable(_choice_rewritable_texts(choice) for choice in response.choices))
        )

    async def _write_ended_stream_text_rewrites(
        self,
        responses_so_far: list["ModelResponseStream"],  # mutable-ok: rewrites the caller's buffered chunks in place
        guardrailed_response: "ModelResponse",
        pre_guardrail_texts: Mapping[tuple[int, int | None], str],
    ) -> None:
        """Write ended-stream guardrail text rewrites back across the buffered
        chunks, one rewrite per rebuilt choice index: the full rewritten text
        lands in that choice's first content-carrying chunk and the rest are
        blanked, the same shape the in-flight write-back uses. Chunks carrying
        only finish_reason or usage stay untouched."""
        post_guardrail_texts: Final = self._rewritable_choice_texts(guardrailed_response)
        rewrites: Final = MappingProxyType(
            {
                position: after
                for position, after in post_guardrail_texts.items()
                if position in pre_guardrail_texts and after != pre_guardrail_texts[position]
            }
        )
        if not rewrites:
            return
        await self._apply_guardrail_responses_to_output_streaming(
            responses=responses_so_far,
            guardrailed_texts=list(rewrites.values()),
            task_mappings=list(rewrites),
        )

    @staticmethod
    def _function_tool_call_shapes(response: "ModelResponse") -> tuple[tuple[str | None, str], ...]:
        return tuple(
            (tool_call.function.name, tool_call.function.arguments)
            for choice in response.choices
            for tool_call in choice.message.tool_calls or ()
            if isinstance(tool_call, ChatCompletionMessageToolCall)
        )

    @staticmethod
    def _function_tool_call_fragments(
        responses_so_far: Sequence["ModelResponseStream"],
    ) -> tuple[tuple[ChatCompletionDeltaToolCall, ...], ...]:
        """Group the stream's function tool-call fragments by the call ``stream_chunk_builder`` rebuilds them into, in
        the order the per-choice rebuild lists the tool calls, keeping only the calls
        ``stream_chunk_builder`` keeps (an id and a name somewhere in the stream)."""
        fragments: Final = tuple(_keyed_function_tool_call_fragments(responses_so_far))
        identified: Final = frozenset(key for key, fragment in fragments if fragment.id)
        named: Final = frozenset(key for key, fragment in fragments if fragment.function.name)
        return tuple(
            tuple(fragment for key, fragment in fragments if key == kept) for kept in sorted(identified & named)
        )

    def _write_ended_stream_tool_call_rewrites(
        self,
        responses_so_far: list["ModelResponseStream"],  # mutable-ok: rewrites the caller's buffered chunks in place
        guardrailed_response: "ModelResponse",
        pre_guardrail_tool_calls: tuple[tuple[str | None, str], ...],
        guardrail_name: str,
    ) -> None:
        """Write ended-stream guardrail tool-call rewrites back across the buffered
        chunks: the rewritten name and full arguments land in the tool call's first
        fragment and the arguments of its later fragments are blanked, mirroring the
        text write-back. A rewrite whose fragments do not line up with the rebuilt tool
        calls is reported as undeliverable, so the pipeline executor discards it and
        releases the original chunks."""
        post_guardrail_tool_calls: Final = self._function_tool_call_shapes(guardrailed_response)
        if post_guardrail_tool_calls == pre_guardrail_tool_calls:
            return
        fragments_by_tool_call: Final = self._function_tool_call_fragments(responses_so_far)
        if len(fragments_by_tool_call) != len(post_guardrail_tool_calls):
            from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

            raise UndeliverableStreamRewrite(
                guardrail_name,
                f"the guardrail returned {len(post_guardrail_tool_calls)} tool calls for a stream that carried "
                f"{len(fragments_by_tool_call)}",
            )
        for before, (name, arguments), fragments in zip(
            pre_guardrail_tool_calls, post_guardrail_tool_calls, fragments_by_tool_call
        ):
            if (name, arguments) == before:
                continue
            head, *tail = fragments
            head.function.name = name
            head.function.arguments = arguments
            for fragment in tail:
                fragment.function.arguments = ""

    @staticmethod
    def _write_ended_stream_server_tool_call_rewrites(
        responses_so_far: Sequence["ModelResponseStream"],
        guardrailed_response: "ModelResponse",
    ) -> None:
        guardrailed_by_id: Final = MappingProxyType(
            {
                (guardrailed_response.choices[choice_position].index, server_tool_call["id"]): server_tool_call
                for (choice_position, _), server_tool_call in _server_tool_call_tasks(guardrailed_response.choices)
            }
        )
        if not guardrailed_by_id:
            return
        original_by_id: Final = MappingProxyType(dict(_streamed_server_tool_calls(responses_so_far)))
        changed_by_choice: Final = MappingProxyType(
            {
                choice_index: changed_server_tool_call_arguments(
                    _choice_server_tool_calls(original_by_id, choice_index),
                    _choice_server_tool_calls(guardrailed_by_id, choice_index),
                )
                for choice_index in frozenset(index for index, _ in guardrailed_by_id)
            }
        )
        for response in responses_so_far:
            for choice in response.choices:
                write_anthropic_server_tool_calls(
                    choice.delta,
                    tuple(
                        guardrailed_by_id.get((choice.index, server_tool_call["id"]), server_tool_call)
                        for server_tool_call in anthropic_server_tool_call_params(choice.delta)
                    ),
                )
                write_anthropic_hosted_web_call_arguments(
                    choice.delta, changed_by_choice.get(choice.index, MappingProxyType({}))
                )

    async def _apply_guardrail_responses_to_output_streaming(
        self,
        responses: Sequence["ModelResponseStream"],
        guardrailed_texts: Sequence[str],
        task_mappings: list[tuple[int, int | None]],
    ) -> None:
        """
        Apply guardrail responses back to output streaming responses.

        For streaming responses, the guardrailed text (which is the combined text from all chunks)
        is placed in the first chunk, and subsequent chunks are cleared.

        Args:
            responses: List of ModelResponseStream objects to modify
            guardrailed_texts: List of guardrailed text responses (combined from all chunks)
            task_mappings: List of tuples (choice_idx, content_idx), where choice_idx
                is the choice's ``index`` field, not its position in a chunk's list

        Override this method to customize how responses are applied to streaming responses.
        """
        # Build a mapping of what guardrailed text to use for each (choice_idx, content_idx)
        guardrail_map: Final = MappingProxyType(
            {task_mappings[index]: text for index, text in enumerate(guardrailed_texts)}
        )

        # Track which choices we've already set the guardrailed text for
        # Key: (choice_idx, content_idx), Value: boolean (True if already set)
        already_set: Final[dict[tuple[int, int | None], bool]] = {}

        # Iterate through all responses and update content, matching each chunk's
        # choice by its index field: on n>1 streams a chunk usually carries one
        # choice at list position 0 whose index names the logical choice.
        rewritten_choice_indices: Final = frozenset(choice_idx for choice_idx, _ in guardrail_map)
        for response in responses:
            for choice in response.choices:
                if choice.index in rewritten_choice_indices and attribute_or_none(choice, "logprobs") is not None:
                    choice.logprobs = None
                if isinstance(choice, StreamingChoices):
                    message = choice.delta
                elif isinstance(choice, Choices):
                    message = choice.message
                else:
                    continue
                content = message.content

                refusal_key: tuple[int, int | None] = (choice.index, _REFUSAL_CONTENT_POSITION)
                if refusal_key in guardrail_map and choice_refusal(choice) is not None:
                    _write_choice_refusal(choice, "" if refusal_key in already_set else guardrail_map[refusal_key])
                    already_set[refusal_key] = True

                preamble_key: tuple[int, int | None] = (choice.index, _JSON_MODE_PREAMBLE_TEXT_POSITION)
                if preamble_key in guardrail_map and _choice_json_mode_preamble_text(choice) is not None:
                    _write_choice_json_mode_preamble_text(
                        choice, "" if preamble_key in already_set else guardrail_map[preamble_key]
                    )
                    already_set[preamble_key] = True

                if content is None:
                    continue

                if isinstance(content, str):
                    str_key: tuple[int, int | None] = (choice.index, None)
                    if str_key in guardrail_map:
                        message.content = guardrail_map[str_key] if str_key not in already_set else ""
                        already_set[str_key] = True

                elif isinstance(content, list):
                    # List content - handle each content item
                    for content_idx, content_item in enumerate(content):
                        if "text" in content_item:
                            list_key: tuple[int, int | None] = (
                                choice.index,
                                content_idx,
                            )
                            if list_key in guardrail_map:
                                if list_key not in already_set:
                                    # First chunk - set the complete guardrailed text
                                    content_item["text"] = guardrail_map[list_key]
                                    already_set[list_key] = True
                                else:
                                    # Subsequent chunks - clear the text
                                    content_item["text"] = ""

    def starts_client_tool_call(self, item: object) -> bool:
        return any(
            _delta_has_client_tool_call(stream_item_field(choice, "delta")) for choice in _stream_chunk_choices(item)
        )

    def _check_streaming_has_ended(self, responses_so_far: Sequence[object]) -> bool:
        """
        True once any relayed chunk carries a non-null ``finish_reason``.

        The unified guardrail's ``end_of_stream_only`` streaming path probes
        this via ``hasattr`` to withhold the terminal chunks until
        end-of-stream moderation runs, so a block can replace the finish
        instead of trailing after a ``finish_reason`` the client already saw.
        """
        return any(
            stream_item_field(choice, "finish_reason") is not None
            for item in responses_so_far
            for choice in _stream_chunk_choices(item)
        )

    def build_block_sse_chunks(
        self,
        exc: "ModifyResponseException",
        stream_started: bool = False,
        responses_so_far: Sequence[object] | None = None,
    ) -> Sequence[bytes]:
        """
        Build OpenAI chat-completions SSE chunks that deliver the guardrail
        block message and terminate the stream cleanly, mirroring the
        non-streaming block response: ``finish_reason`` ``content_filter`` plus
        the real usage the upstream call consumed.

        - ``stream_started`` False (buffered / pre-stream): nothing has been
          sent, so open a standalone completion with a ``role`` delta.
        - ``stream_started`` True (sampling / mid-stream): chunks already
          reached the client, so continue the in-progress completion (reuse its
          id/created/model, content-only delta).

        The proxy's data generator appends ``data: [DONE]`` itself.
        """
        chunk_id, created, model = _blocked_stream_identity(exc, responses_so_far or ())
        prompt_tokens, completion_tokens = blocked_chat_stream_usage(exc.original_response)
        continuation_delta: Final[_BlockedChunkDelta] = {"content": exc.message}
        standalone_delta: Final[_BlockedChunkDelta] = {"role": "assistant", "content": exc.message}
        message_chunk: Final[_BlockedChunk] = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": (
                {
                    "index": 0,
                    "delta": continuation_delta if stream_started else standalone_delta,
                    "finish_reason": None,
                },
            ),
        }
        final_chunk: Final[_BlockedChunk] = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": ({"index": 0, "delta": {}, "finish_reason": "content_filter"},),
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return _chat_sse_chunk(message_chunk), _chat_sse_chunk(final_chunk)


class _BlockedChunkDelta(TypedDict, total=False):
    role: ReadOnly[str]
    content: ReadOnly[str]


class _BlockedChunkChoice(TypedDict):
    index: ReadOnly[int]
    delta: ReadOnly[_BlockedChunkDelta]
    finish_reason: ReadOnly[str | None]


class _BlockedChunkUsage(TypedDict):
    prompt_tokens: ReadOnly[int]
    completion_tokens: ReadOnly[int]
    total_tokens: ReadOnly[int]


class _BlockedChunk(TypedDict):
    id: ReadOnly[str]
    object: ReadOnly[str]
    created: ReadOnly[int]
    model: ReadOnly[str]
    choices: ReadOnly[tuple[_BlockedChunkChoice, ...]]
    usage: NotRequired[ReadOnly[_BlockedChunkUsage]]


def _chat_sse_chunk(payload: _BlockedChunk) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _choice_has_content_to_scan(choice: Choices | StreamingChoices) -> bool:
    body: Final = choice.message if isinstance(choice, Choices) else choice.delta
    return (
        choice_refusal(choice) is not None
        or _choice_json_mode_preamble_text(choice) is not None
        or (isinstance(body.content, str) and bool(body.content))
        or (isinstance(body.tool_calls, list) and len(body.tool_calls) > 0)
        or bool(anthropic_server_tool_call_params(body))
    )


def _mapped_text(choice: Choices, content_idx: int | None) -> object:
    if content_idx == _REFUSAL_CONTENT_POSITION:
        return choice_refusal(choice)
    if content_idx == _JSON_MODE_PREAMBLE_TEXT_POSITION:
        return _choice_json_mode_preamble_text(choice)
    content: Final = choice.message.content
    if isinstance(content, list) and content_idx is not None:
        item: Final[object] = content[content_idx]
        return stream_item_field(item, "text")
    return content


def _without_alternative_tokens(logprobs: object) -> ChoiceLogprobs | None:
    if not isinstance(logprobs, ChoiceLogprobs) or (logprobs.content is None and logprobs.refusal is None):
        return None
    return ChoiceLogprobs.model_validate(
        {
            "content": _selected_tokens_only(logprobs.content),
            "refusal": _selected_tokens_only(logprobs.refusal),
        }
    )


def _selected_tokens_only(
    tokens: Sequence[ChatCompletionTokenLogprob] | None,
) -> tuple[ChatCompletionTokenLogprob, ...] | None:
    if tokens is None:
        return None
    return tuple(token.model_copy(update={"top_logprobs": []}) for token in tokens)


def _write_choice_refusal(choice: Choices | StreamingChoices, refusal: str) -> None:
    setattr(choice_payload(choice), _REFUSAL_FIELD, refusal)


def _choice_json_mode_preamble_text(choice: object) -> str | None:
    fields: Final = as_str_mapping(stream_item_field(choice_payload(choice), "provider_specific_fields"))
    preamble: Final = fields.get(JSON_MODE_PREAMBLE_TEXT_KEY) if fields is not None else None
    return preamble if isinstance(preamble, str) and preamble else None


def _write_choice_json_mode_preamble_text(choice: Choices | StreamingChoices, preamble: str) -> None:
    payload: Final = choice.message if isinstance(choice, Choices) else choice.delta
    existing: Final = as_str_mapping(payload.provider_specific_fields) or {}
    payload.provider_specific_fields = {**existing, JSON_MODE_PREAMBLE_TEXT_KEY: preamble}


def _choice_rewritable_texts(choice: Choices | StreamingChoices) -> Iterator[tuple[tuple[int, int | None], str]]:
    content: Final = stream_item_field(choice_payload(choice), "content")
    if isinstance(content, str):
        yield (choice.index, None), content
    refusal: Final = stream_item_field(choice_payload(choice), _REFUSAL_FIELD)
    if isinstance(refusal, str):
        yield (choice.index, _REFUSAL_CONTENT_POSITION), refusal
    fields: Final = as_str_mapping(stream_item_field(choice_payload(choice), "provider_specific_fields"))
    preamble: Final = fields.get(JSON_MODE_PREAMBLE_TEXT_KEY) if fields is not None else None
    if isinstance(preamble, str):
        yield (choice.index, _JSON_MODE_PREAMBLE_TEXT_POSITION), preamble


def _stream_chunk_choices(item: object) -> Sequence[object]:
    choices: Final = stream_item_field(item, "choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
        return choices
    return ()


def _delta_has_client_tool_call(delta: object) -> bool:
    return bool(stream_item_items(delta, "tool_calls")) or stream_item_field(delta, "function_call") is not None


def _streamed_delta_tool_calls(delta: object) -> tuple[object, ...]:
    function_call: Final = stream_item_field(delta, "function_call")
    legacy: Final = () if function_call is None else (function_call,)
    return anthropic_server_tool_call_params(delta) + stream_item_items(delta, "tool_calls") + legacy


def _input_server_tool_call_tasks(
    messages: Sequence[Mapping[str, object]],
    *,
    skip_system_message: bool,
    skip_tool_message: bool,
    scan_only_tool_results: bool,
) -> Iterator[tuple[tuple[int, int], ChatCompletionAssistantToolCall]]:
    for msg_idx, message in enumerate(messages):
        if role_out_of_guardrail_scope(
            str(message.get("role") or "").lower(),
            skip_system_message=skip_system_message,
            skip_tool_message=skip_tool_message,
            scan_only_tool_results=scan_only_tool_results,
        ):
            continue
        for server_idx, server_tool_call in enumerate(anthropic_server_tool_call_params(message)):
            yield (msg_idx, server_idx), server_tool_call


def _server_tool_call_tasks(
    choices: Sequence[object],
) -> Iterator[tuple[tuple[int, int], ChatCompletionAssistantToolCall]]:
    for choice_idx, choice in enumerate(choices):
        if not isinstance(choice, Choices):
            continue
        for server_idx, server_tool_call in enumerate(anthropic_server_tool_call_params(choice.message)):
            yield (choice_idx, server_idx), server_tool_call


def _streamed_server_tool_calls(
    responses: Sequence["ModelResponseStream"],
) -> Iterator[tuple[tuple[int, str | None], ChatCompletionAssistantToolCall]]:
    for response in responses:
        for choice in response.choices:
            for server_tool_call in anthropic_server_tool_call_params(choice.delta):
                yield (choice.index, server_tool_call["id"]), server_tool_call


def _keyed_function_tool_call_fragments(
    responses: Sequence["ModelResponseStream"],
) -> Iterator[tuple[tuple[int, int, int], ChatCompletionDeltaToolCall]]:
    for key, tool_call in ChunkProcessor.iter_keyed_tool_calls(
        [
            {
                "choices": [
                    {"index": choice.index, "delta": {"tool_calls": choice.delta.tool_calls or ()}}
                    for choice in response.choices
                ]
            }
            for response in responses
        ]
    ):
        if isinstance(tool_call, ChatCompletionDeltaToolCall):
            yield key, tool_call


def _choice_server_tool_calls(
    calls_by_id: Mapping[tuple[int, str | None], ChatCompletionAssistantToolCall], choice_index: int
) -> tuple[ChatCompletionAssistantToolCall, ...]:
    return tuple(call for (index, _), call in calls_by_id.items() if index == choice_index)


def _function_call_of(message: object) -> object:
    if isinstance(message, Mapping):
        return cast("Mapping[str, object]", message).get("function_call")  # cast-ok: a message mapping has str keys
    return getattr(message, "function_call", None)


def _legacy_function_call_tasks(
    messages: Iterable[object],
) -> tuple[tuple[int, dict[str, object]], ...]:  # mutable-ok: the dict shape guardrail tool_calls inputs take
    calls: Final = ((msg_idx, _function_call_of(message)) for msg_idx, message in enumerate(messages))
    return tuple((msg_idx, {"type": "function", "function": call}) for msg_idx, call in calls if call)


def _write_back_legacy_function_calls(
    messages: Sequence[object],
    legacy_function_call_tasks: Sequence[tuple[int, Mapping[str, object]]],
    guardrailed_tool_calls: Sequence[object],
    guardrail_to_apply: "CustomGuardrail",
) -> None:
    writes: Final = (
        (messages[msg_idx], stream_item_field(guardrailed_tool_call, "function"))
        for (msg_idx, sent), guardrailed_tool_call in zip(
            legacy_function_call_tasks, guardrailed_tool_calls, strict=True
        )
        if stream_item_field(guardrailed_tool_call, "function") != sent.get("function")
    )
    for message, function in writes:
        if not isinstance(message, dict) or not isinstance(function, Mapping):
            raise unappliable_request_rewrite(guardrail_to_apply.guardrail_name)
        message["function_call"] = function


def _server_tool_call_input(server_tool_call: ChatCompletionAssistantToolCall) -> dict[str, object]:
    return {
        "id": server_tool_call["id"],
        "type": server_tool_call["type"],
        "function": dict(server_tool_call["function"]),
    }


_TOOL_CALL_FUNCTION_ADAPTER: Final = TypeAdapter(ChatCompletionToolCallFunctionChunk)


def _rewritten_server_tool_call(
    server_tool_call: ChatCompletionAssistantToolCall, guardrailed: object
) -> ChatCompletionAssistantToolCall:
    try:
        function: Final = _TOOL_CALL_FUNCTION_ADAPTER.validate_python(stream_item_field(guardrailed, "function"))
    except ValidationError:
        return server_tool_call
    return ChatCompletionAssistantToolCall(
        id=server_tool_call["id"],
        type=server_tool_call["type"],
        function={**server_tool_call["function"], **function},
    )


def _released_choices(responses_so_far: Sequence[object]) -> Iterator[object]:
    for chunk in responses_so_far:
        yield from _stream_chunk_choices(chunk)


def _choice_indices_with_tool_calls(responses_so_far: Sequence[object]) -> tuple[int, ...]:
    indices: Final = (
        index if isinstance(index := stream_item_field(choice, "index"), int) else 0
        for choice in _released_choices(responses_so_far)
        if _streamed_delta_tool_calls(stream_item_field(choice, "delta"))
    )
    return tuple(dict.fromkeys(indices))


def _blocked_stream_identity(
    exc: "ModifyResponseException", responses_so_far: Sequence[object]
) -> tuple[str, int, str]:
    identified: Final = next(
        (
            (chunk_id, item)
            for item in responses_so_far
            if isinstance(chunk_id := stream_item_field(item, "id"), str) and chunk_id
        ),
        None,
    )
    if identified is None:
        return f"chatcmpl-{uuid.uuid4()}", int(time.time()), exc.model
    chunk_id, source = identified
    created: Final = stream_item_field(source, "created")
    model: Final = stream_item_field(source, "model")
    return (
        chunk_id,
        created if isinstance(created, int) else int(time.time()),
        model if isinstance(model, str) and model else exc.model,
    )
