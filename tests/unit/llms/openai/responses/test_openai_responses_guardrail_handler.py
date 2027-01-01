"""
Unit tests for OpenAI Responses API Guardrail Translation Handler

Tests the handler's ability to process input/output for the Responses API
with guardrail transformations.
"""

import asyncio
import copy
import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from functools import reduce
from itertools import chain
from typing import Any, Final, List, Literal, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import logging
import tracemalloc

import httpx
import pytest


from fastapi import HTTPException
from pydantic import BaseModel
from openai.types.responses.response_function_web_search import ActionSearch
from openai.types.responses import (
    ResponseFunctionWebSearch,
    ResponseCustomToolCall,
    ResponseCustomToolCallInputDeltaEvent,
    ResponseCustomToolCallInputDoneEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response_compaction_item import ResponseCompactionItem

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms import get_guardrail_translation_mapping
from litellm.llms.openai.responses.guardrail_translation.handler import (
    OpenAIResponsesHandler,
)
from litellm.llms.openai.responses.guardrail_translation.tool_merge import merge_guardrailed_tools
from litellm.llms.fireworks_ai.responses.transformation import FireworksAIResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.litellm_core_utils.tool_fields import chat_member_name
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.exceptions import ModifyResponseException
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GenericGuardrailAPI
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeGuardrail
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.types.guardrails import BlockedWord, ContentFilterAction, ContentFilterPattern
from litellm.types.llms.openai import (
    BaseLiteLLMOpenAIResponseObject,
    ChatCompletionToolCallChunk,
    ContentPartAddedEvent,
    ContentPartDoneEvent,
    ContentPartDonePartReasoningText,
    ContentPartDonePartRefusal,
    GenericEvent,
    OutputItemDoneEvent,
    ReasoningSummaryPartDoneEvent,
    ReasoningSummaryTextDeltaEvent,
    ReasoningSummaryTextDoneEvent,
    RefusalDeltaEvent,
    RefusalDoneEvent,
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponsePartAddedEvent,
    ResponsesAPIStreamEvents,
)
from litellm.responses.litellm_completion_transformation.compaction_items import compaction_summary
from litellm.responses.litellm_completion_transformation.reasoning_items import decode_thinking_blocks
from litellm.responses.streaming_iterator import build_synthetic_response_events
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.responses.litellm_completion_transformation.transformation import (
    TOOL_CALLS_CACHE,
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.responses.litellm_completion_transformation.tool_search import build_tool_search_call
from litellm.types.responses.main import (
    CustomToolCallOutputItem,
    build_web_search_call,
    GenericResponseOutputItem,
    OutputText,
    OutputToolSearchCall,
)
from litellm.types.utils import CallTypes, ChatCompletionMessageToolCall, Function, GenericGuardrailAPIInputs
from tests.unit.litellm_core_utils.attribute_forwarder import AttributeForwarder


class MockGuardrail(CustomGuardrail):
    """Mock guardrail for testing that transforms text for requests and blocks responses"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        For requests: Append [GUARDRAILED] to text
        For responses: Block by raising HTTPException (masking responses is no longer supported)
        """
        texts = inputs.get("texts", [])
        if input_type == "response":
            # Responses should be blocked, not masked
            raise HTTPException(
                status_code=400,
                detail={"error": "Response blocked by guardrail", "texts": texts},
            )
        # For requests, we can still mask/transform
        inputs["texts"] = [f"{text} [GUARDRAILED]" for text in texts]
        return inputs


class RecordingMaskingGuardrail(MockGuardrail):
    """MockGuardrail that also records the texts and structured message contents it was shown"""

    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.seen_texts: list[list[str]] = []
        self.seen_message_contents: list[list[object]] = []
        self.seen_tools: list[object] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen_texts.append(list(inputs.get("texts", [])))
        self.seen_message_contents.append([m["content"] for m in inputs.get("structured_messages") or []])
        self.seen_tools.append(inputs.get("tools"))
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


class ToolCallRecordingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.seen_tool_calls: list[object] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen_tool_calls.extend(inputs.get("tool_calls", []))
        return inputs


class LastTextDroppingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": list(inputs.get("texts", []))[:-1]}


class TextsReplacingGuardrail(CustomGuardrail):
    """Answers with the given texts list, or without a texts key at all when given None"""

    def __init__(self, guardrail_name: str, texts: tuple[str, ...] | None) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.texts: Final = texts

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        answer: Final = {key: value for key, value in inputs.items() if key != "texts"}
        return answer if self.texts is None else {**answer, "texts": list(self.texts)}


class PersimmonMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[LiteLLMLoggingObj] = None,
    ) -> GenericGuardrailAPIInputs:
        tool_calls = [
            {
                **tool_call,
                "function": {
                    **tool_call["function"],
                    "arguments": tool_call["function"]["arguments"].replace("persimmon", "[MASKED]"),
                },
            }
            for tool_call in inputs.get("tool_calls", [])
        ]
        return {**inputs, "tool_calls": tool_calls}


class RecordingPersimmonMaskingGuardrail(PersimmonMaskingGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.seen_tool_calls: list[tuple[str, str]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen_tool_calls.extend(
            (tool_call["function"]["name"], tool_call["function"]["arguments"])
            for tool_call in inputs.get("tool_calls", [])
        )
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


class ArgumentsRedactingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        tool_calls = [
            {**tool_call, "function": {**tool_call["function"], "arguments": "[REDACTED]"}}
            for tool_call in inputs.get("tool_calls", [])
        ]
        return {**inputs, "tool_calls": tool_calls}


class FlatShapeGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[LiteLLMLoggingObj] = None,
    ) -> GenericGuardrailAPIInputs:
        flat_tool_calls = [{"name": "exec", "input": "rm -rf /"} for _ in inputs.get("tool_calls", [])]
        return {**inputs, "tool_calls": flat_tool_calls}


class ObjectArgumentsMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        tool_calls = [
            {
                **tool_call,
                "function": {
                    **tool_call["function"],
                    "arguments": json.loads(tool_call["function"]["arguments"].replace("persimmon", "[MASKED]")),
                },
            }
            for tool_call in inputs.get("tool_calls", [])
        ]
        return {**inputs, "tool_calls": tool_calls}


class EchoObjectArgumentsGuardrail(CustomGuardrail):
    def __init__(self, nesting: int = 0, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.nesting = nesting

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        def answer(arguments: object) -> object:
            parsed = arguments if isinstance(arguments, dict) else json.loads(arguments)
            return reduce(lambda inner, _: {"a": inner}, range(self.nesting), parsed)

        tool_calls = [
            {**tool_call, "function": {**tool_call["function"], "arguments": answer(tool_call["function"]["arguments"])}}
            for tool_call in inputs.get("tool_calls", [])
        ]
        return {**inputs, "tool_calls": tool_calls}


class DroppingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[LiteLLMLoggingObj] = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "tool_calls": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail_type", [DroppingGuardrail, FlatShapeGuardrail], ids=["different-count", "no-arguments-string"]
)
async def test_history_tool_call_answer_that_cannot_be_written_back_is_rejected_and_leaves_request_untouched(
    guardrail_type: type[CustomGuardrail],
) -> None:
    guardrail: Final = guardrail_type(guardrail_name="dropper")
    guardrail.scan_tool_calls_as_text = True
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "send_payment", "arguments": '{"note": "x"}'},
        ],
    }
    original: Final = copy.deepcopy(data)

    with pytest.raises(UnappliableRequestRewrite) as excinfo:
        await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert excinfo.value.guardrail_name == "dropper"
    assert data["input"] == original["input"]


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True], ids=["ignored", "rejected-with-tool-call-text-flag"])
async def test_tool_search_call_answer_that_is_not_json_is_not_written_back(strict: bool) -> None:
    guardrail: Final = ArgumentsRedactingGuardrail(guardrail_name="redact")
    guardrail.scan_tool_calls_as_text = strict
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "find the invoice tool"},
            {"type": "tool_search_call", "id": "ts_1", "call_id": "ts_1", "arguments": {"query": "invoices"}},
        ],
    }
    original: Final = copy.deepcopy(data)

    if strict:
        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIResponsesHandler().process_input_messages(data, guardrail)
    else:
        await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert data["input"] == original["input"]


def _only_scanning_tool_results(guardrail: CustomGuardrail) -> CustomGuardrail:
    guardrail.scan_only_tool_results = True
    return guardrail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_guardrail", "masked"),
    [
        (lambda: PersimmonMaskingGuardrail(guardrail_name="mask"), "[MASKED]"),
        (
            lambda: ContentFilterGuardrail(
                guardrail_name="mask-persimmon",
                blocked_words=[BlockedWord(keyword="persimmon", action=ContentFilterAction.MASK)],
            ),
            "[KEYWORD_REDACTED]",
        ),
        (lambda: _only_scanning_tool_results(PersimmonMaskingGuardrail(guardrail_name="mask")), "persimmon"),
    ],
    ids=["guardrail-returns-new-calls", "guardrail-edits-calls-in-place", "only-tool-results-in-scope"],
)
async def test_history_tool_call_arguments_reach_a_text_guardrail_without_the_tool_call_text_flag(
    make_guardrail: Callable[[], CustomGuardrail], masked: str
) -> None:
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "pay", "arguments": '{"note": "plain"}'},
            {"type": "function_call", "call_id": "call_2", "name": "pay", "arguments": '{"note": "persimmon"}'},
            {"type": "tool_search_call", "id": "ts_1", "call_id": "ts_1", "arguments": {"query": "persimmon"}},
            {"type": "tool_search_call", "id": "ts_2", "call_id": "ts_2", "arguments": "find persimmon"},
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, make_guardrail())

    assert [item.get("arguments") for item in data["input"]] == [
        None,
        '{"note": "plain"}',
        f'{{"note": "{masked}"}}',
        {"query": masked},
        f"find {masked}",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True], ids=["default", "tool-call-text-flag"])
async def test_history_tool_call_arguments_a_guardrail_returns_as_an_object_are_written_back(strict: bool) -> None:
    guardrail: Final = ObjectArgumentsMaskingGuardrail(guardrail_name="mask")
    guardrail.scan_tool_calls_as_text = strict
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "pay", "arguments": '{"note":"plain"}'},
            {"type": "function_call", "call_id": "call_2", "name": "pay", "arguments": '{"note":"persimmon","shop":"café"}'},
            {"type": "tool_search_call", "id": "ts_1", "call_id": "ts_1", "arguments": {"query": "persimmon"}},
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert [item.get("arguments") for item in data["input"]] == [
        None,
        '{"note":"plain"}',
        '{"note": "[MASKED]", "shop": "café"}',
        {"query": "[MASKED]"},
    ]


@pytest.mark.asyncio
async def test_history_tool_call_object_answer_with_text_utf8_cannot_hold_is_written_as_escaped_json() -> None:
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "pay", "arguments": '{"note":"persimmon","tag":"\\ud83d"}'},
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, ObjectArgumentsMaskingGuardrail(guardrail_name="mask"))

    assert data["input"][1]["arguments"] == '{"note": "[MASKED]", "tag": "\\ud83d"}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "written"),
    [
        ('{"note":"persimmon","note":"plain"}', '{"note": "plain"}'),
        ('{"pay":{"to":"persimmon","to":"plain"}}', '{"pay": {"to": "plain"}}'),
    ],
    ids=["top-level", "nested"],
)
async def test_history_tool_call_object_answer_equal_to_text_with_a_repeated_key_is_written_back(
    arguments: str, written: str
) -> None:
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "pay", "arguments": arguments},
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, ObjectArgumentsMaskingGuardrail(guardrail_name="mask"))

    assert data["input"][1]["arguments"] == written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "nesting"),
    [({"note": "plain"}, 0), ('{"note":"plain"}', 0), ('{"note":"plain"}', 20000)],
    ids=["object-sent-back-unchanged", "text-sent-back-as-an-equal-object", "object-too-deep-to-write"],
)
async def test_history_tool_call_object_answer_that_changes_nothing_or_cannot_be_written_leaves_the_call_as_sent(
    arguments: object, nesting: int
) -> None:
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "pay", "arguments": arguments},
        ],
    }
    original: Final = copy.deepcopy(data)

    await OpenAIResponsesHandler().process_input_messages(
        data, EchoObjectArgumentsGuardrail(nesting=nesting, guardrail_name="echo")
    )

    assert data["input"] == original["input"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail_type", [DroppingGuardrail, FlatShapeGuardrail], ids=["different-count", "no-arguments-string"]
)
async def test_history_tool_call_answer_that_cannot_be_written_back_is_ignored_without_the_tool_call_text_flag(
    guardrail_type: type[CustomGuardrail],
) -> None:
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "pay the invoice"},
            {"type": "function_call", "call_id": "call_1", "name": "send_payment", "arguments": '{"note": "x"}'},
        ],
    }
    original: Final = copy.deepcopy(data)

    await OpenAIResponsesHandler().process_input_messages(data, guardrail_type(guardrail_name="dropper"))

    assert data["input"] == original["input"]


_SEARCHES_CARRYING_PERSIMMON: Final = {
    "query": {"type": "search", "query": "persimmon harvest"},
    "queries": {"type": "search", "query": "fruit harvest", "queries": ["fruit harvest", "persimmon harvest"]},
    "sources": {
        "type": "search",
        "query": "fruit harvest",
        "sources": [{"type": "url", "url": "https://example.com/persimmon"}],
    },
    "open_page": {"type": "open_page", "url": "https://example.com/persimmon"},
    "find_in_page": {"type": "find_in_page", "url": "https://example.com/fruit", "pattern": "persimmon"},
}
_SEARCH_ITEM_SHAPES: Final = {
    "openai_id": {"id": "ws_68a1f0", "status": "completed"},
    "claude_id": {"id": "ws_srvtoolu_01abc", "status": "completed"},
    "still_searching": {"id": "ws_68a1f1", "status": "searching"},
}


def _search_request(search_item: Mapping[str, object]) -> dict[str, object]:
    return {
        "model": "gpt-6.3-astra",
        "input": [
            {"role": "user", "content": "How is the harvest going?"},
            search_item,
            {"role": "user", "content": "Summarize it."},
        ],
    }


def _persimmon_content_filter(action: ContentFilterAction, *keywords: str) -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="persimmon",
        blocked_words=[BlockedWord(keyword=keyword, action=action) for keyword in keywords or ("persimmon",)],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", _SEARCH_ITEM_SHAPES.values(), ids=_SEARCH_ITEM_SHAPES.keys())
@pytest.mark.parametrize("action", _SEARCHES_CARRYING_PERSIMMON.values(), ids=_SEARCHES_CARRYING_PERSIMMON.keys())
async def test_a_blocked_word_anywhere_in_a_resent_web_search_call_blocks_the_request(
    action: Mapping[str, object], shape: Mapping[str, object]
) -> None:
    data: Final = _search_request({"type": "web_search_call", **shape, "action": dict(action)})

    with pytest.raises(HTTPException) as blocked:
        await OpenAIResponsesHandler().process_input_messages(data, _persimmon_content_filter(ContentFilterAction.BLOCK))

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", _SEARCH_ITEM_SHAPES.values(), ids=_SEARCH_ITEM_SHAPES.keys())
@pytest.mark.parametrize("action", _SEARCHES_CARRYING_PERSIMMON.values(), ids=_SEARCHES_CARRYING_PERSIMMON.keys())
async def test_a_masked_word_anywhere_in_a_resent_web_search_call_is_masked_in_place(
    action: Mapping[str, object], shape: Mapping[str, object]
) -> None:
    search_item: Final = {"type": "web_search_call", **shape, "action": dict(action)}
    data: Final = _search_request(copy.deepcopy(search_item))

    await OpenAIResponsesHandler().process_input_messages(data, _persimmon_content_filter(ContentFilterAction.MASK))

    assert data["input"][1] == json.loads(json.dumps(search_item).replace("persimmon", "[KEYWORD_REDACTED]"))


@pytest.mark.asyncio
async def test_masking_a_resent_web_search_call_leaves_its_id_status_and_type_fields_as_sent() -> None:
    search_item: Final = {
        "type": "web_search_call",
        "id": "ws_search_completed",
        "status": "completed",
        "action": {
            "type": "search",
            "query": "search for a url that completed",
            "sources": [{"type": "url", "url": "https://example.com/a"}],
        },
    }
    data: Final = _search_request(copy.deepcopy(search_item))

    await OpenAIResponsesHandler().process_input_messages(
        data, _persimmon_content_filter(ContentFilterAction.MASK, "search", "url", "completed", "query", "action")
    )

    assert data["input"][1] == {
        **search_item,
        "action": {
            **search_item["action"],
            "query": "[KEYWORD_REDACTED] for a [KEYWORD_REDACTED] that [KEYWORD_REDACTED]",
        },
    }


def _nested_note(depth: int, text: str) -> object:
    return reduce(lambda inner, _: {"note": [inner]}, range(depth), text)


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [3, 60], ids=["shallow", "past-the-depth-bound"])
async def test_text_in_an_extra_web_search_call_field_is_scanned_at_any_depth(depth: int) -> None:
    search_item: Final = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "fruit harvest"},
        "notes": _nested_note(depth, "persimmon orchard"),
        "other_notes": _nested_note(depth, "plum orchard"),
    }
    blocked_request: Final = _search_request(copy.deepcopy(search_item))
    masked_request: Final = _search_request(copy.deepcopy(search_item))

    with pytest.raises(HTTPException):
        await OpenAIResponsesHandler().process_input_messages(
            blocked_request, _persimmon_content_filter(ContentFilterAction.BLOCK)
        )
    await OpenAIResponsesHandler().process_input_messages(
        masked_request, _persimmon_content_filter(ContentFilterAction.MASK)
    )

    assert masked_request["input"][1] == {**search_item, "notes": _nested_note(depth, "[KEYWORD_REDACTED] orchard")}


@pytest.mark.asyncio
async def test_values_that_are_not_text_keep_their_place_in_a_masked_web_search_call() -> None:
    search_item: Final = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "persimmon harvest"},
        "rank": 2,
        "flags": [None, True, "persimmon pie", 0.5, "plum pie"],
    }
    data: Final = _search_request(copy.deepcopy(search_item))

    await OpenAIResponsesHandler().process_input_messages(data, _persimmon_content_filter(ContentFilterAction.MASK))

    assert data["input"][1] == {
        **search_item,
        "action": {"type": "search", "query": "[KEYWORD_REDACTED] harvest"},
        "flags": [None, True, "[KEYWORD_REDACTED] pie", 0.5, "plum pie"],
    }


@pytest.mark.asyncio
async def test_a_guardrail_answering_with_a_different_number_of_texts_refuses_a_resent_search() -> None:
    data: Final = _search_request(
        {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "plum"}}
    )
    original: Final = copy.deepcopy(data)

    with pytest.raises(UnappliableRequestRewrite):
        await OpenAIResponsesHandler().process_input_messages(data, LastTextDroppingGuardrail(guardrail_name="drop"))

    assert data["input"] == original["input"]


class DeepTextBreakingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text if "plum" not in text else "{not json" for text in inputs.get("texts", [])]}


@pytest.mark.asyncio
async def test_a_deep_search_text_the_guardrail_turns_into_invalid_json_refuses_the_request() -> None:
    data: Final = _search_request(
        {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {"type": "search", "query": "persimmon"},
            "notes": _nested_note(DEFAULT_MAX_RECURSE_DEPTH + 5, "plum"),
        }
    )
    original: Final = copy.deepcopy(data)

    with pytest.raises(UnappliableRequestRewrite):
        await OpenAIResponsesHandler().process_input_messages(data, DeepTextBreakingGuardrail(guardrail_name="deep"))

    assert data["input"] == original["input"]


class WholeTextRedactingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": ["[REDACTED]" for _ in inputs.get("texts", [])]}


@pytest.mark.asyncio
async def test_a_whole_text_redaction_replaces_every_text_of_a_resent_search_in_place() -> None:
    search_item: Final = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {
            "type": "search",
            "query": "persimmon",
            "queries": ["persimmon", "persimmon tree"],
            "sources": [{"type": "url", "url": "https://persimmon.example"}],
        },
    }
    data: Final = _search_request(copy.deepcopy(search_item))

    await OpenAIResponsesHandler().process_input_messages(data, WholeTextRedactingGuardrail(guardrail_name="whole"))

    assert data["input"][1] == {
        **search_item,
        "action": {
            "type": "search",
            "query": "[REDACTED]",
            "queries": ["[REDACTED]", "[REDACTED]"],
            "sources": [{"type": "url", "url": "[REDACTED]"}],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword", ["text", "texts", "web_search", "query", "sources", "completed"])
async def test_a_block_word_found_in_no_text_of_a_clean_resent_search_never_blocks_it(keyword: str) -> None:
    data: Final = _search_request(
        {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "plum tree",
                "sources": [{"type": "url", "url": "https://plum.example"}],
            },
        }
    )
    original: Final = copy.deepcopy(data)

    await OpenAIResponsesHandler().process_input_messages(
        data, _persimmon_content_filter(ContentFilterAction.BLOCK, keyword)
    )

    assert data["input"] == original["input"]


@pytest.mark.asyncio
async def test_a_scan_only_tool_results_guardrail_leaves_a_resent_search_unscanned() -> None:
    data: Final = _search_request(
        {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "persimmon"}}
    )
    guardrail: Final = _persimmon_content_filter(ContentFilterAction.BLOCK)
    guardrail.scan_only_tool_results = True
    original: Final = copy.deepcopy(data)

    await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert data["input"] == original["input"]


class LookupCallMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        lookups: Final = [
            {**call, "function": {**call["function"], "arguments": call["function"]["arguments"].replace("zanzibar", "[MASKED]")}}
            for call in inputs.get("tool_calls", [])
            if call["function"]["name"] == "lookup"
        ]
        return {**inputs, "tool_calls": lookups}


@pytest.mark.asyncio
async def test_a_guardrail_answering_only_the_calls_it_changed_still_masks_them_beside_a_resent_search() -> None:
    data: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {"role": "user", "content": "What is the weather?"},
            {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"city": "zanzibar"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
            {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "plum"}},
            {"role": "user", "content": "And tomorrow?"},
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, LookupCallMaskingGuardrail(guardrail_name="lookups"))

    assert data["input"][1]["arguments"] == '{"city": "[MASKED]"}'



class StructuredInputsRecordingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.seen: list[GenericGuardrailAPIInputs] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen.append(copy.deepcopy(inputs))
        return inputs


def _row_texts(row: Mapping[str, object]) -> list[str]:
    content: Final = row.get("content")
    if isinstance(content, str):
        return [content]
    return [part["text"] for part in content or [] if isinstance(part, dict) and isinstance(part.get("text"), str)]


_PLUM_SEARCH: Final = {
    "type": "web_search_call",
    "id": "ws_1",
    "status": "completed",
    "action": {
        "type": "search",
        "query": "plum tree",
        "queries": ["plum tree", "plum orchard"],
        "sources": [{"type": "url", "url": "https://plum.example"}],
    },
}
_PLUM_PAGE: Final = {
    "type": "web_search_call",
    "id": "ws_2",
    "status": "completed",
    "action": {"type": "open_page", "url": "https://plum.example/orchard"},
}
_TEXTLESS_SEARCH: Final = {"type": "web_search_call", "id": "ws_3", "status": "completed", "action": {"type": "search", "query": ""}}
_PLUM_ANSWER: Final = {
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "Plums grow here.", "annotations": []}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "history",
    [
        [_PLUM_SEARCH],
        [_PLUM_SEARCH, _PLUM_PAGE, _PLUM_ANSWER],
        [_PLUM_ANSWER, _PLUM_SEARCH],
        [_PLUM_SEARCH, _TEXTLESS_SEARCH, _PLUM_PAGE],
        [_TEXTLESS_SEARCH],
    ],
    ids=["one-search", "adjacent-searches-then-answer", "answer-then-search", "textless-between", "textless-alone"],
)
async def test_every_text_a_guardrail_gets_sits_in_its_structured_message_in_order_beside_resent_searches(
    history: list[Mapping[str, object]],
) -> None:
    data: Final = {
        "model": "gpt-6.3-astra",
        "input": [{"role": "user", "content": "Find plums."}, *copy.deepcopy(history), {"role": "user", "content": "And now?"}],
    }
    guardrail: Final = StructuredInputsRecordingGuardrail(guardrail_name="recorder")

    await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    seen: Final = guardrail.seen[0]
    assert [text for row in seen["structured_messages"] for text in _row_texts(row)] == seen["texts"]


class StructuredRowMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {
            **inputs,
            "structured_messages": json.loads(
                json.dumps(inputs.get("structured_messages") or []).replace("persimmon", "[MASKED]")
            ),
        }


@pytest.mark.asyncio
async def test_a_structured_message_rewrite_masks_a_resent_search_in_place() -> None:
    search_item: Final = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "persimmon tree", "queries": ["persimmon tree", "fig tree"]},
    }
    data: Final = _search_request(copy.deepcopy(search_item))

    await OpenAIResponsesHandler().process_input_messages(data, StructuredRowMaskingGuardrail(guardrail_name="rows"))

    assert data["input"][1] == {
        **search_item,
        "action": {"type": "search", "query": "[MASKED] tree", "queries": ["[MASKED] tree", "fig tree"]},
    }



class StructuredCopyEchoGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "structured_messages": copy.deepcopy(inputs.get("structured_messages") or [])}


@pytest.mark.asyncio
async def test_two_resent_searches_with_the_same_text_keep_their_own_items_through_a_structured_echo() -> None:
    searches: Final = [
        {"type": "web_search_call", "id": f"ws_{index}", "status": "completed", "action": {"type": "search", "query": "plum tree"}}
        for index in (1, 2)
    ]
    data: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {"role": "user", "content": "Find plums."},
            copy.deepcopy(searches[0]),
            {"role": "user", "content": "Again?"},
            copy.deepcopy(searches[1]),
            {"role": "user", "content": "Which is closer?"},
        ],
    }
    original: Final = copy.deepcopy(data)

    await OpenAIResponsesHandler().process_input_messages(data, StructuredCopyEchoGuardrail(guardrail_name="echo"))

    assert data["input"] == original["input"]


class AnswerRewritingStructuredGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {
            **inputs,
            "structured_messages": json.loads(
                json.dumps(inputs.get("structured_messages") or []).replace("Plums grow here.", "[ANSWER]")
            ),
        }


def _output_texts(items: list[Mapping[str, object]]) -> list[str]:
    return [
        part["text"]
        for item in items
        for part in (item.get("content") if isinstance(item.get("content"), list) else [])
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]


def _hosted_queries(items: list[Mapping[str, object]]) -> list[object]:
    prefix: Final = "Hosted web search: "
    return [
        json.loads(text.removeprefix(prefix)).get("action", {}).get("query")
        for text in _output_texts(items)
        if text.startswith(prefix)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail", "expected_query"),
    [
        (StructuredRowMaskingGuardrail(guardrail_name="rows"), "[MASKED] tree"),
        (AnswerRewritingStructuredGuardrail(guardrail_name="answer"), "persimmon tree"),
    ],
    ids=["search-masked", "answer-only-changed"],
)
async def test_a_structured_rewrite_of_a_merged_row_keeps_the_search_as_one_hosted_search_text(
    guardrail: CustomGuardrail, expected_query: str
) -> None:
    data: Final = {
        "model": "gpt-6.3-astra",
        "input": [
            {"role": "user", "content": "Find fruit."},
            copy.deepcopy(_PLUM_ANSWER),
            {"type": "web_search_call", "id": "ws_9", "status": "completed", "action": {"type": "search", "query": "persimmon tree"}},
            {"role": "user", "content": "And now?"},
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert _hosted_queries(data["input"]) == [expected_query]
    assert expected_query not in _output_texts(data["input"])


@pytest.mark.asyncio
async def test_a_user_message_that_reads_like_a_hosted_search_is_never_taken_for_the_search() -> None:
    search: Final = {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "plum tree"}}
    hosted: Final = OpenAIResponsesHandler().get_structured_messages({"input": [search]})[0]["content"]
    data: Final = {"model": "gpt-6.3-astra", "input": [{"role": "user", "content": hosted}, copy.deepcopy(search)]}
    guardrail: Final = StructuredInputsRecordingGuardrail(guardrail_name="recorder")

    await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    seen: Final = guardrail.seen[0]
    assert seen["structured_messages"][0]["content"] == hosted
    assert [text for row in seen["structured_messages"] for text in _row_texts(row)] == seen["texts"]

class EmptyTextDroppingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.replace("persimmon", "[MASKED]") for text in inputs.get("texts", []) if text]}


@pytest.mark.asyncio
async def test_an_empty_string_in_a_resent_search_never_reaches_guardrails_that_drop_empty_texts() -> None:
    data: Final = _search_request(
        {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {"type": "search", "query": "", "queries": ["persimmon tree", ""]},
        }
    )

    await OpenAIResponsesHandler().process_input_messages(data, EmptyTextDroppingGuardrail(guardrail_name="drop-empty"))

    assert data["input"][1]["action"] == {"type": "search", "query": "", "queries": ["[MASKED] tree", ""]}

@pytest.mark.asyncio
async def test_a_resent_gemini_search_that_no_provider_receives_is_never_scanned() -> None:
    search: Final = gemini_web_search_calls("resp_1", ["persimmon tree"])[0].model_dump()
    data: Final = _search_request(copy.deepcopy(search))

    await OpenAIResponsesHandler().process_input_messages(data, _persimmon_content_filter(ContentFilterAction.BLOCK))

    assert data["input"][1] == search


_TEXT_BLOCKING_SCRIPT: Final = """
def apply_guardrail(inputs, request_data, input_type):
    for text in inputs.get("texts") or []:
        if "persimmon" in text:
            return block("persimmon text")
    return allow()
"""

_TOOL_ALLOWLIST_SCRIPT: Final = """
def apply_guardrail(inputs, request_data, input_type):
    for call in inputs.get("tool_calls") or []:
        if call["function"]["name"] != "lookup":
            return block("tool not allowed")
    return allow()
"""


@pytest.mark.asyncio
async def test_a_custom_code_guardrail_blocks_a_word_in_a_resent_search_through_its_texts() -> None:
    data: Final = _search_request(
        {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "persimmon"}}
    )

    with pytest.raises(ModifyResponseException, match="persimmon text"):
        await OpenAIResponsesHandler().process_input_messages(
            data, CustomCodeGuardrail(custom_code=_TEXT_BLOCKING_SCRIPT, guardrail_name="code")
        )


@pytest.mark.asyncio
async def test_a_tool_allowlisting_custom_code_guardrail_passes_a_resent_search() -> None:
    data: Final = _search_request(
        {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "plum"}}
    )
    original: Final = copy.deepcopy(data)

    await OpenAIResponsesHandler().process_input_messages(
        data, CustomCodeGuardrail(custom_code=_TOOL_ALLOWLIST_SCRIPT, guardrail_name="allowlist")
    )

    assert data["input"] == original["input"]


class TextAndCallMaskingGuardrail(PersimmonMaskingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        masked: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
        return {**masked, "texts": [text.replace("persimmon", "[MASKED]") for text in inputs.get("texts", [])]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "arguments", "output"),
    [
        ({}, '{"q": "[MASKED]"}', "found [MASKED]"),
        ({"scan_only_tool_results": True}, '{"q": "persimmon"}', "found [MASKED]"),
        ({"skip_tool_message_in_guardrail": True}, '{"q": "[MASKED]"}', "found persimmon"),
    ],
    ids=["everything", "only-tool-results", "no-tool-results"],
)
async def test_history_mcp_call_is_scanned_as_a_tool_call_and_its_result(
    scope: Mapping[str, bool], arguments: str, output: str
) -> None:
    guardrail: Final = TextAndCallMaskingGuardrail(guardrail_name="mask")
    for name, value in scope.items():
        setattr(guardrail, name, value)
    call: Final = {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "search", "error": None}
    unfinished: Final = {**call, "id": "mcp_2", "arguments": "{}", "output": None}
    data: Final = {
        "model": "gpt-4o",
        "input": [
            {"type": "message", "role": "user", "content": "look it up"},
            {**call, "arguments": '{"q": "persimmon"}', "output": "found persimmon"},
            unfinished,
        ],
    }

    await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert data["input"][1:] == [{**call, "arguments": arguments, "output": output}, unfinished]


@pytest.mark.asyncio
async def test_history_mcp_call_that_carries_content_still_has_its_content_scanned() -> None:
    item: Final = {"type": "mcp_call", "id": "mcp_1", "name": "search", "arguments": "{}", "content": "buy persimmon"}
    data: Final = {"model": "gpt-4o", "input": [{"role": "user", "content": "look it up"}, item]}

    await OpenAIResponsesHandler().process_input_messages(data, TextAndCallMaskingGuardrail(guardrail_name="mask"))

    assert data["input"][1]["content"] == "buy [MASKED]"


CUSTOM_TOOL_CALL_ITEM = {
    "type": "custom_tool_call",
    "id": "ctc_1",
    "call_id": "call_exec_1",
    "name": "exec",
    "input": "echo persimmon",
    "status": "completed",
}


def _claude_web_calls_and_a_native_search() -> list[ResponseFunctionWebSearch]:
    return [
        build_web_search_call("srvtoolu_1", {"query": "persimmon"}, None, "completed"),
        build_web_search_call("srvtoolu_2", {"url": "https://persimmon.example"}, None, "in_progress", "web_fetch"),
        ResponseFunctionWebSearch(
            id="ws_native",
            type="web_search_call",
            status="completed",
            action=ActionSearch(type="search", query="persimmon"),
        ),
    ]


def _web_call_actions(items: list[object]) -> list[dict[str, object]]:
    return [ResponseFunctionWebSearch.model_validate(item, from_attributes=True).action.model_dump() for item in items]


_MASKED_WEB_CALL_ACTIONS: Final = [
    {"type": "search", "query": "[MASKED]", "queries": ["[MASKED]"], "sources": []},
    {"type": "open_page", "url": "https://[MASKED].example"},
    {"type": "search", "query": "persimmon", "queries": None, "sources": None},
]


class TestOpenAIResponsesHandlerDiscovery:
    """Test that the handler is properly discovered by the guardrail system"""

    def test_handler_discovered_for_responses(self):
        """Test that handler is discovered for CallTypes.responses"""
        handler_class = get_guardrail_translation_mapping(CallTypes.responses)
        assert handler_class == OpenAIResponsesHandler

    def test_handler_discovered_for_aresponses(self):
        """Test that handler is discovered for CallTypes.aresponses"""
        handler_class = get_guardrail_translation_mapping(CallTypes.aresponses)
        assert handler_class == OpenAIResponsesHandler

    def test_handler_has_required_methods(self):
        """Test that handler has required methods"""
        handler = OpenAIResponsesHandler()
        assert hasattr(handler, "process_input_messages")
        assert hasattr(handler, "process_output_response")
        assert callable(handler.process_input_messages)
        assert callable(handler.process_output_response)


class TestOpenAIResponsesHandlerInputProcessing:
    """Test input processing functionality"""

    @pytest.mark.asyncio
    async def test_process_input_string(self):
        """Test processing simple string input"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {"input": "Hello world", "model": "gpt-4"}

        result = await handler.process_input_messages(data, guardrail)

        assert result["input"] == "Hello world [GUARDRAILED]"
        assert result["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_process_input_none(self):
        """Test processing when input is None"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {"model": "gpt-4"}

        result = await handler.process_input_messages(data, guardrail)

        assert "input" not in result
        assert result["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_process_input_list_with_string_content(self):
        """Test processing list input with string content"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {
            "input": [
                {"role": "user", "content": "Hello", "type": "message"},
                {"role": "user", "content": "World", "type": "message"},
            ],
            "model": "gpt-4",
        }

        result = await handler.process_input_messages(data, guardrail)

        assert result["input"][0]["content"] == "Hello [GUARDRAILED]"
        assert result["input"][1]["content"] == "World [GUARDRAILED]"
        assert result["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_compaction_summary_is_scanned_and_rewritten_inside_its_item(self) -> None:
        affinity_prefix: Final = "litellm_enc:bW9kZWxfaWQ6ZGVwLWE=;"
        data: Final = {
            "input": [
                {
                    "type": "compaction",
                    "id": "cmp_1",
                    "encrypted_content": affinity_prefix
                    + json.dumps({"type": "compaction", "content": "Cat is Biscuit."}),
                },
                {"role": "user", "content": "Cat name?", "type": "message"},
            ],
            "model": "claude-sonnet-5-5",
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, MockGuardrail(guardrail_name="t"))

        rewritten: Final = result["input"][0]["encrypted_content"]
        assert rewritten.startswith(affinity_prefix)
        assert json.loads(rewritten.removeprefix(affinity_prefix)) == {
            "type": "compaction",
            "content": "Cat is Biscuit. [GUARDRAILED]",
        }
        assert result["input"][1]["content"] == "Cat name? [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_process_input_list_with_multimodal_content(self):
        """Test processing list input with multimodal content"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.jpg"},
                        },
                    ],
                    "type": "message",
                }
            ],
            "model": "gpt-4",
        }

        result = await handler.process_input_messages(data, guardrail)

        assert result["input"][0]["content"][0]["text"] == "Describe this image [GUARDRAILED]"
        # Image URL should remain unchanged
        assert result["input"][0]["content"][1]["image_url"]["url"] == "https://example.com/image.jpg"

    @pytest.mark.asyncio
    async def test_process_input_with_empty_content(self):
        """Test processing input with empty or None content"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {
            "input": [
                {"role": "user", "content": None, "type": "message"},
                {"role": "user", "content": "", "type": "message"},
            ],
            "model": "gpt-4",
        }

        result = await handler.process_input_messages(data, guardrail)

        # None content should remain None
        assert result["input"][0]["content"] is None
        # Empty string should be processed
        assert result["input"][1]["content"] == " [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_instructions_over_string_input_are_scanned_first_and_rewritten_in_place(self) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = RecordingMaskingGuardrail(guardrail_name="test")
        data = {"model": "gpt-4", "instructions": "Be terse", "input": "Hello"}

        result = await handler.process_input_messages(data, guardrail)

        assert guardrail.seen_texts == [["Be terse", "Hello"]]
        assert guardrail.seen_message_contents == [["Be terse", "Hello"]]
        assert result["instructions"] == "Be terse [GUARDRAILED]"
        assert result["input"] == "Hello [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_instructions_over_list_input_are_scanned_first_and_rewritten_in_place(self) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = RecordingMaskingGuardrail(guardrail_name="test")
        data = {
            "model": "gpt-4",
            "instructions": "Be terse",
            "input": [
                {"role": "user", "content": "Hello"},
                {"role": "user", "content": [{"type": "input_text", "text": "World"}]},
            ],
        }

        result = await handler.process_input_messages(data, guardrail)

        assert guardrail.seen_texts == [["Be terse", "Hello", "World"]]
        assert guardrail.seen_message_contents == [["Be terse", "Hello", [{"type": "text", "text": "World"}]]]
        assert result["instructions"] == "Be terse [GUARDRAILED]"
        assert result["input"] == [
            {"role": "user", "content": "Hello [GUARDRAILED]"},
            {"role": "user", "content": [{"type": "input_text", "text": "World [GUARDRAILED]"}]},
        ]

    @pytest.mark.asyncio
    async def test_empty_instructions_are_not_scanned(self) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = RecordingMaskingGuardrail(guardrail_name="test")
        data = {"model": "gpt-4", "instructions": "", "input": "Hello"}

        result = await handler.process_input_messages(data, guardrail)

        assert guardrail.seen_texts == [["Hello"]]
        assert result["instructions"] == ""
        assert result["input"] == "Hello [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_text_answer_missing_the_instructions_row_is_rejected_and_leaves_request_untouched(self) -> None:
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        handler = OpenAIResponsesHandler()
        guardrail = LastTextDroppingGuardrail(guardrail_name="dropper")
        data = {"model": "gpt-4", "instructions": "Be terse", "input": [{"role": "user", "content": "Hello"}]}
        original = copy.deepcopy(data)

        with pytest.raises(UnappliableRequestRewrite) as excinfo:
            await handler.process_input_messages(data, guardrail)

        assert excinfo.value.guardrail_name == "dropper"
        assert data["instructions"] == original["instructions"]
        assert data["input"] == original["input"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answered_texts", [None, ()], ids=["no_texts_key", "empty_texts"])
    @pytest.mark.parametrize("data_input", ["Hello", [{"role": "user", "content": "Hello"}]])
    async def test_answer_without_texts_leaves_instructions_and_input_untouched_like_chat_completions(
        self, answered_texts: tuple[str, ...] | None, data_input: str | list[dict[str, str]]
    ) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = TextsReplacingGuardrail(guardrail_name="silent", texts=answered_texts)
        data = {"model": "gpt-4", "instructions": "Be terse", "input": data_input}
        original = copy.deepcopy(data)

        result = await handler.process_input_messages(data, guardrail)

        assert result["instructions"] == original["instructions"]
        assert result["input"] == original["input"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("extra_fields", "replayed"),
        [
            ({}, False),
            ({"cache_control": {"type": "ephemeral"}}, False),
            ({"provider_specific_fields": {"source": "client"}}, False),
            ({"role": "developer", "content": "persimmon orchard"}, True),
            ({"content": "persimmon orchard"}, True),
        ],
        ids=[
            "gemini_search",
            "with_cache_control",
            "with_provider_specific_fields",
            "with_role_and_content",
            "with_content",
        ],
    )
    @pytest.mark.parametrize(
        ("config", "model"),
        [(OpenAIResponsesAPIConfig(), "gpt-6.2-sol"), (FireworksAIResponsesAPIConfig(), "kimi-k3")],
        ids=["openai", "fireworks_ai"],
    )
    async def test_a_resent_search_item_reaches_the_provider_only_when_the_guardrail_saw_it(
        self, extra_fields: dict[str, object], replayed: bool, config: OpenAIResponsesAPIConfig, model: str
    ) -> None:
        search: Final = {**gemini_web_search_calls("resp_1", ["persimmon tree"])[0].model_dump(), **extra_fields}
        history: Final = [search, {"role": "user", "content": "Which fruit?"}]
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="recorder")

        await OpenAIResponsesHandler().process_input_messages(
            {"model": model, "input": copy.deepcopy(history)}, guardrail
        )
        request: Final = config.transform_responses_api_request(
            model=model,
            input=copy.deepcopy(history),
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        guardrail_saw_it: Final = "persimmon" in json.dumps(guardrail.seen_message_contents, default=str)
        assert guardrail_saw_it == ("persimmon" in json.dumps(request, default=str))
        assert guardrail_saw_it == replayed


def _skipping_system(guardrail: CustomGuardrail) -> CustomGuardrail:
    guardrail.skip_system_message_in_guardrail = True
    return guardrail


class TestSkipSystemMessageScopesInstructions:
    """skip_system_message_in_guardrail keeps the Responses system prompt out of the scan the same
    way it keeps chat `system` messages and Anthropic top-level `system` out: instructions and
    system-role input items leave both texts and structured_messages, and rewrites leave them verbatim."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("data_input", ["Hello", [{"role": "user", "content": "Hello"}]])
    async def test_instructions_are_neither_scanned_nor_rewritten(self, data_input: str | list[dict[str, str]]) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = _skipping_system(RecordingMaskingGuardrail(guardrail_name="test"))
        data = {"model": "gpt-4", "instructions": "Be terse", "input": data_input}

        result = await handler.process_input_messages(data, guardrail)

        assert guardrail.seen_texts == [["Hello"]]
        assert guardrail.seen_message_contents == [["Hello"]]
        assert result["instructions"] == "Be terse"
        rewritten = result["input"][0]["content"] if isinstance(data_input, list) else result["input"]
        assert rewritten == "Hello [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_system_input_items_leave_scope_and_user_items_still_align_with_structured_messages(self) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = _skipping_system(RecordingMaskingGuardrail(guardrail_name="test"))
        data = {
            "model": "gpt-4",
            "instructions": "Be terse",
            "input": [
                {"role": "system", "content": "House rules"},
                {"role": "developer", "content": "Dev note"},
                {"role": "user", "content": [{"type": "input_text", "text": "World"}]},
            ],
        }

        result = await handler.process_input_messages(data, guardrail)

        assert guardrail.seen_texts == [["Dev note", "World"]]
        assert guardrail.seen_message_contents == [["Dev note", [{"type": "text", "text": "World"}]]]
        assert result["instructions"] == "Be terse"
        assert result["input"] == [
            {"role": "system", "content": "House rules"},
            {"role": "developer", "content": "Dev note [GUARDRAILED]"},
            {"role": "user", "content": [{"type": "input_text", "text": "World [GUARDRAILED]"}]},
        ]

    @pytest.mark.asyncio
    async def test_only_system_content_means_nothing_is_scanned(self) -> None:
        handler = OpenAIResponsesHandler()
        guardrail = _skipping_system(RecordingMaskingGuardrail(guardrail_name="test"))
        data = {"model": "gpt-4", "instructions": "Be terse", "input": [{"role": "system", "content": "Rules"}]}
        original = copy.deepcopy(data)

        result = await handler.process_input_messages(data, guardrail)

        assert guardrail.seen_texts == []
        assert result == original

    @pytest.mark.asyncio
    async def test_structured_rewrite_of_the_scoped_rows_keeps_the_skipped_system_prompt(self) -> None:
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [
                {"role": "system", "content": "House rules"},
                {"role": "user", "content": "memo " * 400},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, _skipping_system(StructuredRewriteGuardrail()))

        assert result["instructions"] == "Answer from the memo only."
        assert [(item["role"], _texts(item)) for item in result["input"]] == [
            ("system", ["House rules"]),
            ("user", [COMPRESSED_MARKER]),
            ("assistant", ["Understood."]),
            ("user", ["What is the codename?"]),
        ]

    @pytest.mark.asyncio
    async def test_full_coverage_claim_over_only_the_scoped_rows_still_keeps_the_skipped_system_prompt(self) -> None:
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [
                {"role": "system", "content": "House rules"},
                {"role": "user", "content": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, _skipping_system(ScopedRowsFullCoverageGuardrail()))

        assert result["instructions"] == "Answer from the memo only."
        assert [(item["role"], _texts(item)) for item in result["input"]] == [
            ("system", ["House rules"]),
            ("user", [COMPRESSED_MARKER]),
            ("user", ["What is the codename?"]),
        ]

    @pytest.mark.asyncio
    async def test_full_coverage_claim_over_the_whole_request_is_installed_without_a_second_merge(self) -> None:
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [
                {"role": "system", "content": "House rules"},
                {"role": "user", "content": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, _skipping_system(RebuildingFullCoverageGuardrail()))

        assert result["instructions"] == "Answer from the memo only."
        assert [(item["role"], _texts(item)) for item in result["input"]] == [
            ("system", ["House rules"]),
            ("user", [COMPRESSED_MARKER]),
            ("user", ["What is the codename?"]),
        ]


_TOOL_TURNS: Final = (
    (
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        "function_call_output",
    ),
    (
        {"type": "custom_tool_call", "call_id": "call_1", "name": "run_sql", "input": "select 1"},
        "custom_tool_call_output",
    ),
)


def _tool_result_request(call_item: dict[str, str], output_type: str, output: object) -> dict[str, object]:
    return {
        "model": "gpt-5.4-mini",
        "input": [
            {"role": "user", "content": "Weather?"},
            call_item,
            {"type": output_type, "call_id": "call_1", "output": output},
        ],
    }


def _bedrock_guardrail(
    name: str, bedrock_api: Callable[[httpx.Request], httpx.Response], **settings: bool
) -> BedrockGuardrail:
    return BedrockGuardrail(
        guardrail_name=name,
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock_api)),
        **settings,
    )


def _bedrock_block_texts(request: httpx.Request) -> list[str]:
    return [block["text"]["text"] for block in json.loads(request.content)["content"]]


class TestToolResultItemsReachTextsGuardrails:
    """A Responses tool result is scanned and rewritten in its `output` field the way a chat `tool`
    message's content is, and skip_tool_message_in_guardrail keeps it out of the scan the same way."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("call_item", "output_type"), _TOOL_TURNS, ids=["function", "custom"])
    async def test_string_output_is_scanned_and_rewritten_in_place(
        self, call_item: dict[str, str], output_type: str
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, "SECRET forecast"), guardrail
        )

        assert guardrail.seen_texts == [["Weather?", "SECRET forecast"]]
        assert result["input"] == [
            {"role": "user", "content": "Weather? [GUARDRAILED]"},
            call_item,
            {"type": output_type, "call_id": "call_1", "output": "SECRET forecast [GUARDRAILED]"},
        ]

    @pytest.mark.asyncio
    async def test_content_part_output_is_scanned_and_rewritten_in_its_part(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        image_part: Final = {"type": "input_image", "image_url": "https://example.com/map.png"}

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(
                call_item, output_type, [{"type": "input_text", "text": "SECRET forecast"}, image_part]
            ),
            guardrail,
        )

        assert guardrail.seen_texts == [["Weather?", "SECRET forecast"]]
        assert result["input"][2]["output"] == [
            {"type": "input_text", "text": "SECRET forecast [GUARDRAILED]"},
            image_part,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("part_type", ["input_text", "output_text"])
    async def test_text_only_parts_are_scanned_and_rewritten_part_by_part(self, part_type: str) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        parts: Final = [
            {"type": part_type, "text": "SECRET forecast: ", "annotations": []},
            {"type": part_type, "text": "sunny"},
        ]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, parts), guardrail
        )

        assert guardrail.seen_texts == [["Weather?", "SECRET forecast: ", "sunny"]]
        assert result["input"][2]["output"] == [
            {"type": part_type, "text": "SECRET forecast:  [GUARDRAILED]", "annotations": []},
            {"type": part_type, "text": "sunny [GUARDRAILED]"},
        ]

    @pytest.mark.asyncio
    async def test_a_pattern_ending_at_a_part_boundary_blocks_like_it_does_on_chat(self) -> None:
        access_key: Final = "AKIA" + "SYNTHETIC0000000"
        content_filter: Final = ContentFilterGuardrail(
            guardrail_name="secrets",
            patterns=[
                ContentFilterPattern(
                    pattern_type="prebuilt", pattern_name="aws_access_key", action=ContentFilterAction.BLOCK
                )
            ],
        )
        call_item, output_type = _TOOL_TURNS[0]
        parts: Final = [
            {"type": "input_text", "text": f"key={access_key}"},
            {"type": "input_text", "text": "region=us-east-1"},
        ]

        with pytest.raises(HTTPException) as blocked:
            await OpenAIResponsesHandler().process_input_messages(
                _tool_result_request(call_item, output_type, parts), content_filter
            )

        assert blocked.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output",
        [
            [{"type": "tool_reference", "tool_name": "get_weather"}],
            [{"type": "input_text", "text": ""}, {"type": "tool_reference", "tool_name": "get_weather"}],
        ],
        ids=["reference_only", "empty_text_and_reference"],
    )
    async def test_tool_reference_output_without_text_is_scanned_as_its_json(self, output: object) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]

        await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, output), guardrail
        )

        assert guardrail.seen_texts == [["Weather?", json.dumps(output)]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("call_item", "output_type"), _TOOL_TURNS, ids=["function", "custom"])
    @pytest.mark.parametrize(
        "empty_output",
        ["", None, [], *[[{"type": kind, "text": ""}] for kind in ("input_text", "output_text", "text")]],
        ids=["empty_string", "null", "empty_list", "input_text", "output_text", "text"],
    )
    async def test_empty_tool_output_sends_no_text_and_stays_as_sent(
        self, call_item: dict[str, str], output_type: str, empty_output: object
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, empty_output), guardrail
        )

        assert guardrail.seen_texts == [["Weather?"]]
        assert guardrail.seen_message_contents == [["Weather?", None]]
        assert result["input"][2] == {"type": output_type, "call_id": "call_1", "output": empty_output}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("latest_user_only", [False, True], ids=["all_texts", "latest_user_only"])
    @pytest.mark.parametrize(
        "tool_output",
        [
            {"type": "function_call_output", "call_id": "call_1", "output": ""},
            {"type": "function_call_output", "call_id": "call_1", "output": None},
            {
                "type": "computer_call_output",
                "call_id": "call_1",
                "output": {"type": "computer_screenshot", "file_id": "file-screen"},
            },
        ],
        ids=["empty_string", "null", "file_id_screenshot"],
    )
    async def test_bedrock_masking_applies_to_a_request_with_a_textless_tool_output(
        self, tool_output: dict[str, object], latest_user_only: bool
    ) -> None:
        sent_texts: Final[list[list[str]]] = []

        def bedrock_masking_emails(request: httpx.Request) -> httpx.Response:
            texts: Final = _bedrock_block_texts(request)
            sent_texts.append(texts)
            outputs: Final = [{"text": text.replace("jane@example.com", "{EMAIL}")} for text in texts]
            return httpx.Response(200, json={"action": "GUARDRAIL_INTERVENED", "outputs": outputs})

        guardrail: Final = _bedrock_guardrail(
            "bedrock-pre", bedrock_masking_emails, experimental_use_latest_role_message_only=latest_user_only
        )

        request: Final = {
            "model": "gpt-5.4-mini",
            "input": [
                {"role": "user", "content": "Look up the order."},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                copy.deepcopy(tool_output),
                {"role": "user", "content": "Email jane@example.com the result."},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        expected_texts: Final = (
            [["Email jane@example.com the result."]]
            if latest_user_only
            else [["Look up the order.", "Email jane@example.com the result."]]
        )
        assert sent_texts == expected_texts
        assert result["input"][3]["content"] == "Email {EMAIL} the result."
        assert result["input"][2] == tool_output

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_output",
        [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": "order 42"}, {"type": "input_text", "text": "shipped"}],
            },
            {"type": "mcp_call", "id": "mcp_1", "name": "lookup", "arguments": "{}", "output": "order 42"},
        ],
        ids=["multi_part", "mcp_call"],
    )
    async def test_bedrock_latest_user_masking_applies_after_a_tool_output(
        self, tool_output: dict[str, object]
    ) -> None:
        sent_texts: Final[list[list[str]]] = []

        def bedrock_masking_emails(request: httpx.Request) -> httpx.Response:
            texts: Final = _bedrock_block_texts(request)
            sent_texts.append(texts)
            outputs: Final = [{"text": text.replace("jane@example.com", "{EMAIL}")} for text in texts]
            return httpx.Response(200, json={"action": "GUARDRAIL_INTERVENED", "outputs": outputs})

        guardrail: Final = _bedrock_guardrail(
            "bedrock-pre", bedrock_masking_emails, experimental_use_latest_role_message_only=True
        )
        request: Final = {
            "model": "gpt-5.4-mini",
            "input": [
                {"role": "user", "content": "Look up the order."},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                copy.deepcopy(tool_output),
                {"role": "user", "content": "Email jane@example.com the result."},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert sent_texts == [["Email jane@example.com the result."]]
        assert result["input"][3]["content"] == "Email {EMAIL} the result."
        assert result["input"][2] == tool_output

    @pytest.mark.asyncio
    async def test_bedrock_only_scan_new_messages_scans_only_the_new_tool_result(self) -> None:
        sent_texts: Final[list[list[str]]] = []

        def bedrock_allowing(request: httpx.Request) -> httpx.Response:
            sent_texts.append(_bedrock_block_texts(request))
            return httpx.Response(200, json={"action": "NONE", "outputs": []})

        guardrail: Final = _bedrock_guardrail("bedrock-incremental", bedrock_allowing, only_scan_new_messages=True)

        first_turn: Final = [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "Paris: sunny"},
        ]
        second_turn: Final = [
            *first_turn,
            {"type": "function_call", "call_id": "call_2", "name": "get_weather", "arguments": '{"city": "Rome"}'},
            {"type": "function_call_output", "call_id": "call_2", "output": "Rome: rain"},
        ]
        session: Final = {"litellm_session_id": f"session-{uuid.uuid4()}"}

        for turn in (first_turn, second_turn):
            await OpenAIResponsesHandler().process_input_messages(
                {"model": "gpt-5.4-mini", "input": copy.deepcopy(turn), **session}, guardrail
            )

        assert sent_texts == [["Weather in Paris and Rome?", "Paris: sunny"], ["Rome: rain"]]

    @pytest.mark.asyncio
    async def test_file_id_screenshot_is_not_scanned_as_text_or_rewritten(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        screenshot_output: Final = {
            "type": "computer_call_output",
            "call_id": "cu_1",
            "output": {"type": "computer_screenshot", "file_id": "file-SECRET-screen"},
        }
        request: Final = {
            "model": "gpt-5.4-mini",
            "input": [
                {"role": "user", "content": "Open the page"},
                {"type": "computer_call", "call_id": "cu_1", "id": "cu_1", "action": {"type": "screenshot"}},
                copy.deepcopy(screenshot_output),
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_texts == [["Open the page"]]
        assert result["input"][2] == screenshot_output

    @pytest.mark.asyncio
    async def test_text_parts_between_file_images_are_rewritten_in_place(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        logo_part: Final = {"type": "input_image", "file_id": "file-logo"}
        image_part: Final = {"type": "input_image", "file_id": "file-map"}
        parts: Final = [
            logo_part,
            {"type": "input_text", "text": "SECRET forecast: "},
            image_part,
            {"type": "input_text", "text": "sunny"},
        ]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, parts), guardrail
        )

        assert guardrail.seen_texts == [["Weather?", "SECRET forecast: ", "sunny"]]
        assert result["input"][2]["output"] == [
            logo_part,
            {"type": "input_text", "text": "SECRET forecast:  [GUARDRAILED]"},
            image_part,
            {"type": "input_text", "text": "sunny [GUARDRAILED]"},
        ]

    @pytest.mark.asyncio
    async def test_dict_output_is_rewritten_as_the_text_the_guardrail_returns(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, {"result": "SECRET forecast"}), guardrail
        )

        assert result["input"][2]["output"] == '{"result": "SECRET forecast"} [GUARDRAILED]'

    @pytest.mark.asyncio
    async def test_dict_output_the_guardrail_leaves_unchanged_stays_a_dict(self) -> None:
        guardrail: Final = TextsReplacingGuardrail(guardrail_name="test", texts=("[MASKED]", '{"result": "sunny"}'))
        call_item, output_type = _TOOL_TURNS[0]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, {"result": "sunny"}), guardrail
        )

        assert result["input"][0]["content"] == "[MASKED]"
        assert result["input"][2]["output"] == {"result": "sunny"}

    @pytest.mark.asyncio
    async def test_tool_result_without_call_id_is_scanned_and_masked_like_its_structured_row(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        orphan: Final = {"type": output_type, "output": "SECRET orphan"}
        request: Final = {
            "model": "gpt-5.4-mini",
            "input": [
                {"role": "user", "content": "Weather?"},
                call_item,
                dict(orphan),
                {"type": output_type, "call_id": "call_1", "output": "SECRET forecast"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_texts == [["Weather?", "SECRET orphan", "SECRET forecast"]]
        assert "SECRET orphan" in guardrail.seen_message_contents[0]
        assert result["input"][2]["output"] == "SECRET orphan [GUARDRAILED]"
        assert result["input"][3]["output"] == "SECRET forecast [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_a_textless_output_sharing_a_call_id_keeps_the_text_output_in_structured_messages(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        request: Final = _tool_result_request(call_item, output_type, "")
        request["input"].append({"type": output_type, "call_id": "call_1", "output": "SECRET forecast"})

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_texts == [["Weather?", "SECRET forecast"]]
        assert "SECRET forecast" in guardrail.seen_message_contents[0]
        assert "" not in guardrail.seen_message_contents[0]
        assert result["input"][3]["output"] == "SECRET forecast [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_multi_part_outputs_sharing_a_call_id_each_keep_their_own_text_in_structured_messages(
        self,
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        request: Final = _tool_result_request(
            call_item,
            output_type,
            [{"type": "input_text", "text": "first "}, {"type": "input_text", "text": "output"}],
        )
        request["input"].append(
            {
                "type": output_type,
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": "second "}, {"type": "input_text", "text": "output"}],
            }
        )

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_texts == [["Weather?", "first ", "output", "second ", "output"]]
        assert guardrail.seen_message_contents[0][2:] == [
            [{"type": "text", "text": "first "}, {"type": "text", "text": "output"}],
            [{"type": "text", "text": "second "}, {"type": "text", "text": "output"}],
        ]
        assert [part["text"] for part in result["input"][3]["output"]] == [
            "second  [GUARDRAILED]",
            "output [GUARDRAILED]",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "textless_output",
        [
            {"type": "function_call_output", "call_id": "call_1", "output": ""},
            {"type": "function_call_output", "call_id": "call_1", "output": None},
            {
                "type": "computer_call_output",
                "call_id": "call_1",
                "output": {"type": "computer_screenshot", "file_id": "file-screen"},
            },
        ],
        ids=["empty_string", "null", "file_id_screenshot"],
    )
    async def test_multi_part_output_sharing_a_call_id_with_a_textless_output_lists_its_parts_in_structured_messages(
        self, textless_output: dict[str, object]
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]
        request: Final = _tool_result_request(
            call_item,
            output_type,
            [{"type": "input_text", "text": "first "}, {"type": "input_text", "text": "output"}],
        )
        request["input"].append(copy.deepcopy(textless_output))

        await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_texts == [["Weather?", "first ", "output"]]
        assert guardrail.seen_message_contents[0][2:] == [
            [{"type": "text", "text": "first "}, {"type": "text", "text": "output"}],
        ]

    @pytest.mark.asyncio
    async def test_tool_result_item_is_scanned_like_function_call_output(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, _ = _TOOL_TURNS[0]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, "tool_result", "SECRET forecast"), guardrail
        )

        assert guardrail.seen_texts == [["Weather?", "SECRET forecast"]]
        assert guardrail.seen_message_contents[0][2] == "SECRET forecast"
        assert result["input"][2]["output"] == "SECRET forecast [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_text_only_parts_the_guardrail_leaves_unchanged_keep_their_parts(self) -> None:
        call_item, output_type = _TOOL_TURNS[0]
        parts: Final = [{"type": "input_text", "text": "SECRET forecast: "}, {"type": "input_text", "text": "sunny"}]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, copy.deepcopy(parts)), CustomGuardrail(guardrail_name="test")
        )

        assert result["input"][2]["output"] == parts

    @pytest.mark.asyncio
    async def test_text_parts_a_structured_guardrail_returns_unchanged_keep_their_parts(self) -> None:
        class StructuredEchoGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {**inputs, "structured_messages": copy.deepcopy(inputs.get("structured_messages") or [])}

        call_item, output_type = _TOOL_TURNS[0]
        parts: Final = [
            {"type": "output_text", "text": "SECRET forecast: ", "annotations": []},
            {"type": "output_text", "text": "sunny"},
        ]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, copy.deepcopy(parts)),
            StructuredEchoGuardrail(guardrail_name="t"),
        )

        assert result["input"][2]["output"] == parts

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("output", "expected_texts"),
        [
            pytest.param("SECRET forecast", ["SECRET forecast"], id="string"),
            pytest.param([{"type": "input_text", "text": "SECRET forecast"}], ["SECRET forecast"], id="one_part"),
            pytest.param(
                [{"type": "input_text", "text": "SECRET "}, {"type": "output_text", "text": "forecast"}],
                ["SECRET ", "forecast"],
                id="parts",
            ),
            pytest.param(
                [
                    {"type": "input_text", "text": "SECRET "},
                    {"type": "input_image", "image_url": "https://example.com/map.png"},
                    {"type": "input_text", "text": ""},
                    {"type": "input_text", "text": "forecast"},
                ],
                ["SECRET ", "forecast"],
                id="parts_with_image",
            ),
            pytest.param(
                [
                    {"type": "input_text", "text": "SECRET forecast"},
                    {"type": "summary_text", "text": "not tool output"},
                ],
                ["SECRET forecast"],
                id="non_text_part_with_text_field",
            ),
            pytest.param(
                ["SECRET forecast", {"type": "input_text", "text": "visible"}],
                ["visible"],
                id="non_dict_part",
            ),
            pytest.param({"result": "SECRET forecast"}, ['{"result": "SECRET forecast"}'], id="dict"),
            pytest.param(
                [{"type": "input_image", "file_id": "file-map"}],
                ['[{"type": "input_image", "file_id": "file-map"}]'],
                id="no_text_parts",
            ),
            pytest.param({"type": "input_image", "image_url": "https://example.com/map.png"}, [], id="single_image"),
        ],
    )
    async def test_tool_result_texts_match_the_structured_tool_message(
        self, output: object, expected_texts: list[str]
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        call_item, output_type = _TOOL_TURNS[0]

        await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, output), guardrail
        )

        tool_content: Final = guardrail.seen_message_contents[0][2]
        structured_texts: Final = (
            [tool_content]
            if isinstance(tool_content, str)
            else [part["text"] for part in tool_content if part.get("type") == "text"]
        )
        tool_texts: Final = guardrail.seen_texts[0][1:]
        assert tool_texts == expected_texts
        assert tool_texts == structured_texts

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("call_item", "output_type"), _TOOL_TURNS, ids=["function", "custom"])
    async def test_skip_tool_message_keeps_the_tool_result_out_of_texts_and_rows(
        self, call_item: dict[str, str], output_type: str
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        guardrail.skip_tool_message_in_guardrail = True
        tool_result: Final = {"type": output_type, "call_id": "call_1", "output": "SECRET forecast"}

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            _tool_result_request(call_item, output_type, "SECRET forecast"), guardrail
        )

        assert guardrail.seen_texts == [["Weather?"]]
        assert "SECRET forecast" not in guardrail.seen_message_contents[0]
        assert result["input"][0] == {"role": "user", "content": "Weather? [GUARDRAILED]"}
        assert result["input"][2] == tool_result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("call_item", "output_type"), _TOOL_TURNS, ids=["function", "custom"])
    async def test_scan_only_tool_results_sends_only_the_tool_result(
        self, call_item: dict[str, str], output_type: str
    ) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        guardrail.scan_only_tool_results = True
        tool: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}
        request: Final = {
            **_tool_result_request(call_item, output_type, "SECRET forecast"),
            "instructions": "Answer briefly",
            "tools": [tool],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_texts == [["SECRET forecast"]]
        assert guardrail.seen_message_contents == [["SECRET forecast"]]
        assert guardrail.seen_tools == [None]
        assert result["instructions"] == "Answer briefly"
        assert result["tools"] == [tool]
        assert result["input"] == [
            {"role": "user", "content": "Weather?"},
            call_item,
            {"type": output_type, "call_id": "call_1", "output": "SECRET forecast [GUARDRAILED]"},
        ]

    @pytest.mark.asyncio
    async def test_scan_only_tool_results_appends_tools_the_guardrail_adds(self) -> None:
        added_tool: Final = {
            "type": "function",
            "function": {"name": "retrieve", "description": "Fetch the full text", "parameters": {"type": "object"}},
        }
        renamed_original: Final = {
            "type": "function",
            "function": {"name": "get_weather", "description": "rewritten", "parameters": {"type": "object"}},
        }

        class ToolAddingGuardrail(RecordingMaskingGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
                return {**masked, "tools": [renamed_original, added_tool]}

        guardrail: Final = ToolAddingGuardrail(guardrail_name="test")
        guardrail.scan_only_tool_results = True
        call_item, output_type = _TOOL_TURNS[0]
        tool: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}
        request: Final = {**_tool_result_request(call_item, output_type, "SECRET forecast"), "tools": [tool]}

        result: Final = await OpenAIResponsesHandler().process_input_messages(request, guardrail)

        assert guardrail.seen_tools == [None]
        assert result["tools"][0] == tool
        assert [(t["type"], t["name"]) for t in result["tools"]] == [
            ("function", "get_weather"),
            ("function", "retrieve"),
        ]
        assert result["tools"][1]["description"] == "Fetch the full text"

    @pytest.mark.asyncio
    async def test_scan_only_tool_results_leaves_a_request_without_tool_results_unscanned(self) -> None:
        guardrail: Final = RecordingMaskingGuardrail(guardrail_name="test")
        guardrail.scan_only_tool_results = True
        request: Final = {"model": "gpt-5.4-mini", "instructions": "Answer briefly", "input": "Weather?"}

        result: Final = await OpenAIResponsesHandler().process_input_messages(dict(request), guardrail)

        assert guardrail.seen_texts == []
        assert result == request


class TestOpenAIResponsesHandlerOutputProcessing:
    """Test output processing functionality"""

    @pytest.mark.asyncio
    async def test_process_output_response_simple(self):
        """Test processing simple output response - should block, not mask

        After unified_guardrail.py changes, responses can only be blocked/rejected, not masked.
        This test verifies that the guardrail properly blocks responses.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        # Create a mock response with dict format (works with current handler)
        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Hello user"},
                    ],
                }
            ],
        )

        # Response should be blocked, not masked
        with pytest.raises(HTTPException) as exc_info:
            await handler.process_output_response(response, guardrail)

        assert exc_info.value.status_code == 400
        assert "Response blocked by guardrail" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_process_output_response_multiple_items(self):
        """Test processing output response with multiple output items - should block, not mask

        After unified_guardrail.py changes, responses can only be blocked/rejected, not masked.
        This test verifies that the guardrail properly blocks responses with multiple items.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        # Use dict format (works with current handler)
        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "First message"},
                    ],
                },
                {
                    "type": "message",
                    "id": "msg_124",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Second message"},
                    ],
                },
            ],
        )

        # Response should be blocked, not masked
        with pytest.raises(HTTPException) as exc_info:
            await handler.process_output_response(response, guardrail)

        assert exc_info.value.status_code == 400
        assert "Response blocked by guardrail" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_process_output_response_multiple_content_items(self):
        """Test processing output response with multiple content items - should block, not mask

        After unified_guardrail.py changes, responses can only be blocked/rejected, not masked.
        This test verifies that the guardrail properly blocks responses with multiple content items.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        # Use dict format (works with current handler)
        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Part 1"},
                        {"type": "output_text", "text": "Part 2"},
                    ],
                }
            ],
        )

        # Response should be blocked, not masked
        with pytest.raises(HTTPException) as exc_info:
            await handler.process_output_response(response, guardrail)

        assert exc_info.value.status_code == 400
        assert "Response blocked by guardrail" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_process_output_response_with_dict_format(self):
        """Test processing output response with dict format - should block, not mask

        After unified_guardrail.py changes, responses can only be blocked/rejected, not masked.
        This test verifies blocking works even when content items are dicts instead of OutputText objects.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        # Simulate response with dict content (which can happen in some cases)
        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Hello from dict"},
                    ],
                }
            ],
        )

        # Response should be blocked, not masked
        with pytest.raises(HTTPException) as exc_info:
            await handler.process_output_response(response, guardrail)

        assert exc_info.value.status_code == 400
        assert "Response blocked by guardrail" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_process_output_response_no_text_content(self):
        """Test that handler skips processing when there's no text content"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[],
        )

        result = await handler.process_output_response(response, guardrail)

        # Should return unchanged response
        assert result == response

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "event_class, event_type",
        [
            (ResponseCompletedEvent, "response.completed"),
            (ResponseIncompleteEvent, "response.incomplete"),
            (ResponseFailedEvent, "response.failed"),
        ],
    )
    async def test_process_output_response_masks_the_reply_a_terminal_stream_event_carries_and_returns_the_event(
        self,
        event_class: type[ResponseCompletedEvent | ResponseIncompleteEvent | ResponseFailedEvent],
        event_type: str,
    ) -> None:
        reply: Final = ResponsesAPIResponse(
            id="resp_terminal",
            created_at=1234567890,
            output=[
                ResponseOutputMessage(
                    id="msg_terminal",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(annotations=[], text="Call 212-555-0187", type="output_text")],
                )
            ],
        )
        event: Final = event_class.model_validate({"type": event_type, "response": reply})

        result: Final = await OpenAIResponsesHandler().process_output_response(
            event, TextsReplacingGuardrail(guardrail_name="mask", texts=("Call <PHONE_NUMBER>",))
        )

        assert type(result) is event_class
        assert result.response.output_text == "Call <PHONE_NUMBER>"


class TestOpenAIResponsesHandlerHelperMethods:
    """Test helper methods"""

    def test_has_text_content_with_text(self):
        """Test _has_text_content returns True when text exists"""
        handler = OpenAIResponsesHandler()

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                GenericResponseOutputItem(
                    type="message",
                    id="msg_123",
                    status="completed",
                    role="assistant",
                    content=[
                        OutputText(type="output_text", text="Hello", annotations=None),
                    ],
                )
            ],
        )

        assert handler._has_text_content(response) is True

    def test_has_text_content_without_text(self):
        """Test _has_text_content returns False when no text exists"""
        handler = OpenAIResponsesHandler()

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[],
        )

        assert handler._has_text_content(response) is False

    def test_has_text_content_with_empty_text(self):
        """Test _has_text_content with empty text values"""
        handler = OpenAIResponsesHandler()

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                GenericResponseOutputItem(
                    type="message",
                    id="msg_123",
                    status="completed",
                    role="assistant",
                    content=[
                        OutputText(type="output_text", text="", annotations=None),
                    ],
                )
            ],
        )

        # Empty string should still return False
        assert handler._has_text_content(response) is False

    def test_has_text_content_with_dict_format(self):
        """Test _has_text_content with dict-based output items"""
        handler = OpenAIResponsesHandler()

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Hello"},
                    ],
                }
            ],
        )

        assert handler._has_text_content(response) is True


class TestOpenAIResponsesHandlerEdgeCases:
    """Test edge cases and error handling"""

    @pytest.mark.asyncio
    async def test_process_input_with_non_list_non_string(self):
        """Test processing when input is neither string nor list"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {"input": 123, "model": "gpt-4"}  # Invalid type

        result = await handler.process_input_messages(data, guardrail)

        # Should return data unchanged
        assert result["input"] == 123

    @pytest.mark.asyncio
    async def test_process_input_mixed_content_types(self):
        """Test processing with mixed content types in list"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {
            "input": [
                {"role": "user", "content": "String content", "type": "message"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "List content"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "http://example.com"},
                        },
                    ],
                    "type": "message",
                },
            ],
            "model": "gpt-4",
        }

        result = await handler.process_input_messages(data, guardrail)

        assert result["input"][0]["content"] == "String content [GUARDRAILED]"
        assert result["input"][1]["content"][0]["text"] == "List content [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_process_output_with_none_text(self):
        """Test processing output when text field is None"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        response = ResponsesAPIResponse(
            id="resp_123",
            created_at=1234567890,
            model="gpt-4",
            object="response",
            status="completed",
            output=[
                GenericResponseOutputItem(
                    type="message",
                    id="msg_123",
                    status="completed",
                    role="assistant",
                    content=[
                        OutputText(type="output_text", text=None, annotations=None),
                    ],
                )
            ],
        )

        result = await handler.process_output_response(response, guardrail)

        # Should skip processing and return unchanged
        assert result == response


class TestOpenAIResponsesHandlerToolCallExtraction:
    """Test tool call extraction functionality"""

    def test_extract_tool_call_from_function_call_output(self):
        """Test extracting tool calls from ResponseFunctionToolCall in response output"""
        handler = OpenAIResponsesHandler()

        # Create output item matching the user's provided response structure
        output_item = ResponseFunctionToolCall(
            arguments='{"location":"Boston, MA","unit":"celsius"}',
            call_id="call_4SjsMeA6DUHwGKaE87ZojgOF",
            name="get_current_weather",
            type="function_call",
            id="fc_0a8bd293ceb771ca00693240cb185c8196b4b4d23948c6ac88",
            status="completed",
        )

        texts_to_check: List[str] = []
        images_to_check: List[str] = []
        tool_calls_to_check: List[ChatCompletionToolCallChunk] = []
        task_mappings: List[Tuple[int, int]] = []

        # Extract tool calls
        handler._extract_output_text_and_images(
            output_item=output_item,
            output_idx=0,
            texts_to_check=texts_to_check,
            images_to_check=images_to_check,
            task_mappings=task_mappings,
            tool_calls_to_check=tool_calls_to_check,
        )

        # Verify tool call was extracted
        assert len(tool_calls_to_check) == 1
        assert len(texts_to_check) == 0  # No text content in tool call

        # Verify tool call structure
        tool_call = tool_calls_to_check[0]
        assert tool_call["id"] == "call_4SjsMeA6DUHwGKaE87ZojgOF"
        assert tool_call["type"] == "function"
        assert tool_call["function"]["name"] == "get_current_weather"
        assert tool_call["function"]["arguments"] == '{"location":"Boston, MA","unit":"celsius"}'
        assert tool_call["index"] == 0

    def test_extract_tool_call_from_dict_format(self):
        """Test extracting tool calls from dict representation of function call"""
        handler = OpenAIResponsesHandler()

        # Create output item as dict (another format that may be encountered)
        output_item = {
            "arguments": '{"location":"Boston, MA","unit":"celsius"}',
            "call_id": "call_4SjsMeA6DUHwGKaE87ZojgOF",
            "name": "get_current_weather",
            "type": "function_call",
            "id": "fc_0a8bd293ceb771ca00693240cb185c8196b4b4d23948c6ac88",
            "status": "completed",
        }

        texts_to_check: List[str] = []
        images_to_check: List[str] = []
        tool_calls_to_check: List[Any] = []
        task_mappings: List[Tuple[int, int]] = []

        # Extract tool calls
        handler._extract_output_text_and_images(
            output_item=output_item,
            output_idx=0,
            texts_to_check=texts_to_check,
            images_to_check=images_to_check,
            task_mappings=task_mappings,
            tool_calls_to_check=tool_calls_to_check,
        )

        # Verify tool call was extracted
        assert len(tool_calls_to_check) == 1
        assert len(texts_to_check) == 0  # No text content in tool call

        # Verify tool call structure
        tool_call = tool_calls_to_check[0]
        assert tool_call["id"] == "call_4SjsMeA6DUHwGKaE87ZojgOF"
        assert tool_call["type"] == "function"
        assert tool_call["function"]["name"] == "get_current_weather"
        assert tool_call["function"]["arguments"] == '{"location":"Boston, MA","unit":"celsius"}'

    @pytest.mark.parametrize(
        "output_item",
        [
            dict(CUSTOM_TOOL_CALL_ITEM),
            CustomToolCallOutputItem(**CUSTOM_TOOL_CALL_ITEM),
            ResponseCustomToolCall(**{key: value for key, value in CUSTOM_TOOL_CALL_ITEM.items() if key != "status"}),
        ],
        ids=["dict", "litellm_typed", "openai_typed"],
    )
    def test_extract_custom_tool_call_input_as_arguments(self, output_item):
        handler = OpenAIResponsesHandler()
        texts_to_check: List[str] = []
        tool_calls_to_check: List[Any] = []

        handler._extract_output_text_and_images(
            output_item=output_item,
            output_idx=2,
            texts_to_check=texts_to_check,
            images_to_check=[],
            task_mappings=[],
            tool_calls_to_check=tool_calls_to_check,
        )

        assert texts_to_check == []
        assert tool_calls_to_check == [
            {
                "id": "call_exec_1",
                "type": "function",
                "function": {"name": "exec", "arguments": "echo persimmon"},
                "index": 2,
            }
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("typed", [False, True], ids=["dict", "typed"])
    async def test_process_output_response_writes_tool_call_rewrites_back(self, typed):
        handler = OpenAIResponsesHandler()
        function_call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_fn_1",
            "name": "lookup_fruit",
            "arguments": '{"fruit": "persimmon"}',
            "status": "completed",
        }
        message = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "running persimmon", "annotations": []}],
        }
        payload = {
            "id": "resp_1",
            "created_at": 1,
            "model": "gpt-5.6",
            "object": "response",
            "status": "completed",
            "output": [message, function_call, dict(CUSTOM_TOOL_CALL_ITEM)],
        }
        response = ResponsesAPIResponse.model_validate(payload) if typed else payload

        result = await handler.process_output_response(response, PersimmonMaskingGuardrail(guardrail_name="mask"))

        output = result.output if typed else result["output"]
        function_item, custom_item = output[1], output[2]
        assert (function_item.arguments if typed else function_item["arguments"]) == '{"fruit": "[MASKED]"}'
        assert (custom_item.input if typed else custom_item["input"]) == "echo [MASKED]"
        assert (custom_item.name if typed else custom_item["name"]) == "exec"
        assert (output[0].content[0].text if typed else output[0]["content"][0]["text"]) == "running persimmon"

    @staticmethod
    def _custom_tool_call_response(item: dict) -> dict:
        return {
            "id": "resp_1",
            "created_at": 1,
            "model": "gpt-5.6",
            "object": "response",
            "status": "completed",
            "output": [item],
        }

    @pytest.mark.asyncio
    async def test_process_output_response_ignores_tool_call_rewrites_in_another_shape(self):
        handler = OpenAIResponsesHandler()
        response = self._custom_tool_call_response(dict(CUSTOM_TOOL_CALL_ITEM))

        result = await handler.process_output_response(response, FlatShapeGuardrail(guardrail_name="flat"))

        assert result["output"][0]["input"] == "echo persimmon"
        assert result["output"][0]["name"] == "exec"

    @pytest.mark.asyncio
    async def test_process_output_response_warns_when_guardrail_drops_tool_calls(self, caplog):
        handler = OpenAIResponsesHandler()
        response = self._custom_tool_call_response(dict(CUSTOM_TOOL_CALL_ITEM))

        with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
            result = await handler.process_output_response(response, DroppingGuardrail(guardrail_name="dropper"))

        assert result["output"][0]["input"] == "echo persimmon"
        assert any(
            "dropper" in record.getMessage() and "0 tool calls for the 1 scanned" in record.getMessage()
            for record in caplog.records
        )

    @pytest.mark.asyncio
    async def test_process_output_response_keeps_a_nameless_custom_tool_call_nameless(self):
        handler = OpenAIResponsesHandler()
        nameless_item = {key: value for key, value in CUSTOM_TOOL_CALL_ITEM.items() if key != "name"}
        response = self._custom_tool_call_response(nameless_item)

        result = await handler.process_output_response(response, PersimmonMaskingGuardrail(guardrail_name="mask"))

        assert result["output"][0]["input"] == "echo [MASKED]"
        assert "name" not in result["output"][0]

    @pytest.mark.asyncio
    async def test_process_output_response_scans_and_rewrites_a_tool_search_call(self):
        handler = OpenAIResponsesHandler()
        guardrail = RecordingPersimmonMaskingGuardrail(guardrail_name="mask")
        response = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="claude-sonnet-5-5",
            object="response",
            status="completed",
            output=[build_tool_search_call("srvtoolu_1", '{"query": "persimmon"}', "completed")],
        )

        result = await handler.process_output_response(response, guardrail)

        assert guardrail.seen_tool_calls == [("tool_search", '{"query": "persimmon"}')]
        search_call = result.output[0]
        assert isinstance(search_call, OutputToolSearchCall)
        assert search_call.arguments == {"query": "[MASKED]"}
        assert search_call.call_id == "srvtoolu_1"
        assert "name" not in search_call.model_dump()

    @pytest.mark.asyncio
    async def test_process_output_response_scans_and_rewrites_claude_web_calls_but_not_native_search(self):
        guardrail: Final = RecordingPersimmonMaskingGuardrail(guardrail_name="mask")
        response: Final = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="claude-sonnet-5-5",
            object="response",
            status="completed",
            output=_claude_web_calls_and_a_native_search(),
        )

        result: Final = await OpenAIResponsesHandler().process_output_response(response, guardrail)

        assert guardrail.seen_tool_calls == [
            ("web_search", '{"query": "persimmon"}'),
            ("web_fetch", '{"url": "https://persimmon.example"}'),
        ]
        assert [item.type for item in result.output] == ["web_search_call"] * 3
        assert _web_call_actions(result.output) == _MASKED_WEB_CALL_ACTIONS

    @pytest.mark.asyncio
    async def test_process_output_response_blocks_a_gemini_web_search_query_with_a_blocked_word(self):
        content_filter: Final = ContentFilterGuardrail(
            guardrail_name="block-persimmon",
            blocked_words=[BlockedWord(keyword="persimmon", action=ContentFilterAction.BLOCK)],
        )
        response: Final = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="gemini-3-pro-preview",
            object="response",
            status="completed",
            output=[*gemini_web_search_calls("resp_1", ["persimmon tree"]), _message_item("a fig")],
        )

        with pytest.raises(HTTPException) as blocked:
            await OpenAIResponsesHandler().process_output_response(response, content_filter, request_data={})

        assert blocked.value.status_code == 400

    @pytest.mark.asyncio
    async def test_process_output_response_never_returns_original_search_arguments_after_a_non_json_rewrite(self):
        response = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="claude-sonnet-5-5",
            object="response",
            status="completed",
            output=[build_tool_search_call("srvtoolu_1", '{"query": "persimmon"}', "completed")],
        )

        result = await OpenAIResponsesHandler().process_output_response(
            response, ArgumentsRedactingGuardrail(guardrail_name="redact")
        )

        search_call = result.output[0]
        assert isinstance(search_call, OutputToolSearchCall)
        assert search_call.arguments == {}
        assert search_call.status == "incomplete"
        assert "persimmon" not in result.model_dump_json()

    @pytest.mark.asyncio
    async def test_process_output_response_with_tool_calls(self):
        """Test processing output response containing function tool calls"""
        handler = OpenAIResponsesHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        # Create a full response matching user's provided structure
        response = ResponsesAPIResponse(
            id="resp_zlasw86v56zobnneYprKIagz33tpQeh7arqL9mrI1oec47HNQLGz0VL0PpM9z67EADHExs7UjtyGqpoBKcM9oR6icMGx826UsXnlvu3ZvIyrVA1CaMgeaMo9H5DdQMhvmXtriqXpikuyYbIsko97x8GvtBIoSCcovM9s5KCwJ4eWSjfr51d6-GwLIMkCNbQI6AN11uYyIKrIfCt_9j7FZdBnRHhZ0_zE7E1LYWQPm9G9_nPmTyh9FXNLUZ9Uib1SejrCetPargnpQeBibaXqPoj_pXFKvgc-_-znG5IWEsM8WH9Pjbm6uWEwpUiCxt8yfjQGEADqaluLAts1mnzQVEhCtZbU67QG3ebSG-rXtBw511f2pJPzZ8kI4hPISmZL8Co3LmIrdpmzzb02sQRoH3v4HCwzVGXgtRwRYkdpffebYElQWzvYDhqIHFHKNavfF8mC5AVPvPRA5h1Pf3utTf26",
            created_at=1764901066,
            model="gpt-4.1-mini-2025-04-14",
            object="response",
            status="completed",
            output=[
                ResponseFunctionToolCall(
                    arguments='{"location":"Boston, MA","unit":"celsius"}',
                    call_id="call_4SjsMeA6DUHwGKaE87ZojgOF",
                    name="get_current_weather",
                    type="function_call",
                    id="fc_0a8bd293ceb771ca00693240cb185c8196b4b4d23948c6ac88",
                    status="completed",
                )
            ],
        )

        # Response should be blocked since MockGuardrail blocks responses
        with pytest.raises(HTTPException) as exc_info:
            await handler.process_output_response(response, guardrail)

        assert exc_info.value.status_code == 400
        assert "Response blocked by guardrail" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_namespaced_function_call_reaches_output_guardrails_in_the_unchanged_tool_call_shape(self):
        guardrail: Final = ToolCallRecordingGuardrail(guardrail_name="recorder")
        response: Final = ResponsesAPIResponse(
            id="resp_namespaced",
            created_at=1764901066,
            model="gpt-5.5",
            object="response",
            status="completed",
            output=[
                ResponseFunctionToolCall(
                    arguments='{"city":"Paris"}',
                    call_id="call_namespaced",
                    name="get_weather",
                    namespace="weather_tools",
                    type="function_call",
                    id="fc_namespaced",
                    status="completed",
                )
            ],
        )

        await OpenAIResponsesHandler().process_output_response(response, guardrail)

        assert guardrail.seen_tool_calls == [
            {
                "id": "call_namespaced",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                "index": 0,
            }
        ]

    def test_extract_mixed_content_with_text_and_tool_calls(self):
        """Test extracting both text and tool calls from response"""
        handler = OpenAIResponsesHandler()

        # Create a response with both text and tool call outputs
        texts_to_check: List[str] = []
        images_to_check: List[str] = []
        tool_calls_to_check: List[Any] = []
        task_mappings: List[Tuple[int, int]] = []

        # First extract from a message output
        text_output = {
            "type": "message",
            "id": "msg_123",
            "status": "completed",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "I'll check the weather for you"},
            ],
        }

        handler._extract_output_text_and_images(
            output_item=text_output,
            output_idx=0,
            texts_to_check=texts_to_check,
            images_to_check=images_to_check,
            task_mappings=task_mappings,
            tool_calls_to_check=tool_calls_to_check,
        )

        # Then extract from a tool call output
        tool_call_output = ResponseFunctionToolCall(
            arguments='{"location":"Boston, MA","unit":"celsius"}',
            call_id="call_4SjsMeA6DUHwGKaE87ZojgOF",
            name="get_current_weather",
            type="function_call",
            id="fc_0a8bd293ceb771ca00693240cb185c8196b4b4d23948c6ac88",
            status="completed",
        )

        handler._extract_output_text_and_images(
            output_item=tool_call_output,
            output_idx=1,
            texts_to_check=texts_to_check,
            images_to_check=images_to_check,
            task_mappings=task_mappings,
            tool_calls_to_check=tool_calls_to_check,
        )

        # Verify both were extracted
        assert len(texts_to_check) == 1
        assert texts_to_check[0] == "I'll check the weather for you"
        assert len(tool_calls_to_check) == 1
        assert tool_calls_to_check[0]["function"]["name"] == "get_current_weather"

    def test_extract_text_from_basemodel_instance(self):
        """Test extracting text from GenericResponseOutputItem as BaseModel instance

        This test verifies that _extract_output_text_and_images correctly handles
        GenericResponseOutputItem when passed as a Pydantic BaseModel instance
        (not as a dict). This addresses the issue where isinstance(output_item, BaseModel)
        was failing because the handler was importing BaseModel from openai instead of pydantic.
        """
        handler = OpenAIResponsesHandler()

        # Create a proper GenericResponseOutputItem instance (Pydantic BaseModel)
        output_item = GenericResponseOutputItem(
            type="message",
            id="msg_123",
            status="completed",
            role="assistant",
            content=[
                OutputText(
                    type="output_text",
                    text="Hi! My name is Ishaan.",
                    annotations=[],
                )
            ],
        )

        texts_to_check: List[str] = []
        images_to_check: List[str] = []
        tool_calls_to_check: List[Any] = []
        task_mappings: List[Tuple[int, int]] = []

        # Extract text from the BaseModel instance
        handler._extract_output_text_and_images(
            output_item=output_item,
            output_idx=0,
            texts_to_check=texts_to_check,
            images_to_check=images_to_check,
            task_mappings=task_mappings,
            tool_calls_to_check=tool_calls_to_check,
        )

        # Verify text was extracted correctly
        assert len(texts_to_check) == 1
        assert texts_to_check[0] == "Hi! My name is Ishaan."
        assert len(task_mappings) == 1
        assert task_mappings[0] == (0, 0)  # (output_idx, content_idx)
        assert len(tool_calls_to_check) == 0  # No tool calls in this output

    def test_extract_text_from_basemodel_with_multiple_content_items(self):
        """Test extracting multiple text items from GenericResponseOutputItem BaseModel

        This test verifies that the handler correctly processes a BaseModel instance
        with multiple content items in the content array.
        """
        handler = OpenAIResponsesHandler()

        # Create GenericResponseOutputItem with multiple content items
        output_item = GenericResponseOutputItem(
            type="message",
            id="msg_456",
            status="completed",
            role="assistant",
            content=[
                OutputText(
                    type="output_text",
                    text="First paragraph.",
                    annotations=[],
                ),
                OutputText(
                    type="output_text",
                    text="Second paragraph.",
                    annotations=[],
                ),
                OutputText(
                    type="output_text",
                    text="Third paragraph.",
                    annotations=[],
                ),
            ],
        )

        texts_to_check: List[str] = []
        images_to_check: List[str] = []
        tool_calls_to_check: List[Any] = []
        task_mappings: List[Tuple[int, int]] = []

        # Extract all text items
        handler._extract_output_text_and_images(
            output_item=output_item,
            output_idx=0,
            texts_to_check=texts_to_check,
            images_to_check=images_to_check,
            task_mappings=task_mappings,
            tool_calls_to_check=tool_calls_to_check,
        )

        # Verify all text items were extracted
        assert len(texts_to_check) == 3
        assert texts_to_check[0] == "First paragraph."
        assert texts_to_check[1] == "Second paragraph."
        assert texts_to_check[2] == "Third paragraph."
        assert len(task_mappings) == 3
        assert task_mappings[0] == (0, 0)
        assert task_mappings[1] == (0, 1)
        assert task_mappings[2] == (0, 2)


class MockPassThroughGuardrail(CustomGuardrail):
    """Mock guardrail that passes through without blocking - for testing streaming fallback behavior"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        """Simply return inputs unchanged"""
        return inputs


class MockRecordingGuardrail(MockPassThroughGuardrail):
    """Pass-through guardrail that records every apply_guardrail inputs payload"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seen_inputs: List[GenericGuardrailAPIInputs] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen_inputs.append(inputs)
        return inputs


class TestOpenAIResponsesHandlerStreamingOutputProcessing:
    """Test streaming output processing functionality"""

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_empty_output(self):
        """Test that streaming response with empty output doesn't raise IndexError

        This test verifies the fix for the bug where accessing model_response_choices[0]
        would raise IndexError when the response.completed event has an empty output array.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Simulate a response.completed streaming event with empty output
        responses_so_far = [
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "output": [],  # Empty output - this was causing the IndexError
                    "status": "completed",
                },
            }
        ]

        # This should not raise IndexError
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses unchanged
        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_missing_output_key(self):
        """Test that streaming response with missing output key doesn't raise IndexError

        This test verifies the handler gracefully handles when the response dict
        doesn't contain an 'output' key at all.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Simulate a response.completed streaming event with missing output key
        responses_so_far = [
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "status": "completed",
                    # No 'output' key - get() will return []
                },
            }
        ]

        # This should not raise IndexError
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses unchanged
        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_null_response(self):
        handler = OpenAIResponsesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")
        responses_so_far = [{"type": "response.completed", "response": None}]

        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_unrecognized_output_type(self):
        """Test that streaming response with unrecognized output types doesn't raise IndexError

        This test verifies the handler gracefully handles when output items are of
        unrecognized types that _convert_response_output_to_choices skips over.
        """
        handler = OpenAIResponsesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Simulate a response.completed streaming event with unrecognized output type
        responses_so_far = [
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "output": [
                        {
                            "type": "unknown_type",  # Unrecognized type
                            "id": "item_123",
                            "data": "some data",
                        }
                    ],
                    "status": "completed",
                },
            }
        ]

        # This should not raise IndexError
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses unchanged
        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_streamed_text_fallback_sends_the_response_model_to_the_guardrail(self):
        handler: Final = OpenAIResponsesHandler()
        guardrail: Final = MockRecordingGuardrail(guardrail_name="test")

        await handler.process_output_streaming_response(
            responses_so_far=[
                {"type": "response.output_text.delta", "item_id": "msg_1", "content_index": 0, "delta": "Hello"},
                {"type": "response.output_text.delta", "item_id": "msg_1", "content_index": 0, "delta": " world"},
                {
                    "type": "response.completed",
                    "response": {"id": "resp_1", "model": "gpt-5.4-mini", "output": [], "status": "completed"},
                },
            ],
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert guardrail.seen_inputs == [{"texts": ["Hello world"], "model": "gpt-5.4-mini"}]

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_with_valid_output(self):
        """Test that streaming response with valid output still works correctly"""
        handler = OpenAIResponsesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Simulate a response.completed streaming event with valid message output
        responses_so_far = [
            {
                "type": "response.created",
                "response": {"id": "resp_123"},
            },
            {
                "type": "response.output_item.added",
                "item": {"type": "message", "id": "msg_123"},
            },
            {
                "type": "response.content_part.added",
                "part": {"type": "output_text", "text": ""},
            },
            {
                "type": "response.output_text.delta",
                "delta": "Hello",
            },
            {
                "type": "response.output_text.delta",
                "delta": " world",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_123",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "Hello world"},
                            ],
                        }
                    ],
                    "status": "completed",
                },
            },
        ]

        # This should process successfully
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses
        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_writes_back_guardrailed_text(self):
        """Guardrailed text must be written back into the response.completed chunk in-place."""

        class RewriteGuardrail(CustomGuardrail):
            """Replaces '<TOKEN_1>' with 'john@example.com' to simulate PII unmasking."""

            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: Optional[Any] = None,
            ) -> GenericGuardrailAPIInputs:
                texts = inputs.get("texts", [])
                inputs["texts"] = [t.replace("<TOKEN_1>", "john@example.com") for t in texts]
                return inputs

        handler = OpenAIResponsesHandler()
        guardrail = RewriteGuardrail(guardrail_name="test-rewrite")

        responses_so_far = [
            {"type": "response.output_text.delta", "delta": "send to "},
            {"type": "response.output_text.delta", "delta": "<TOKEN_1>"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "model": "gpt-4o",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_123",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "send to <TOKEN_1>"},
                            ],
                        }
                    ],
                    "status": "completed",
                },
            },
        ]

        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        completed_chunk = next(c for c in result if isinstance(c, dict) and c.get("type") == "response.completed")
        output_text = completed_chunk["response"]["output"][0]["content"][0]["text"]
        assert output_text == "send to john@example.com", (
            f"Expected PII token to be unmasked in response.completed output, got: {output_text!r}"
        )

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_pass_through_unchanged(self):
        """A pass-through guardrail must not modify the output text."""
        handler = OpenAIResponsesHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="pass-through")

        original_text = "No PII here, just normal text."
        responses_so_far = [
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_456",
                    "model": "gpt-4o",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_456",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": original_text}],
                        }
                    ],
                    "status": "completed",
                },
            }
        ]

        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        output_text = result[-1]["response"]["output"][0]["content"][0]["text"]
        assert output_text == original_text

    @staticmethod
    def _ended_stream_events() -> List[dict]:
        content = [{"type": "output_text", "text": "hello world"}]
        item = {
            "type": "message",
            "id": "msg_123",
            "status": "completed",
            "role": "assistant",
            "content": content,
        }
        return [
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hello "},
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "world"},
            {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "hello world"},
            {
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "hello world"},
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {**item, "content": [dict(c) for c in content]},
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "model": "gpt-4o",
                    "output": [{**item, "content": [dict(c) for c in content]}],
                    "status": "completed",
                },
            },
        ]

    @staticmethod
    def _masking_guardrail(*, in_place: bool = False) -> CustomGuardrail:
        class MaskWorld(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: Optional[Any] = None,
            ) -> GenericGuardrailAPIInputs:
                texts = inputs.get("texts", [])
                if in_place:
                    texts[0] = texts[0].replace("world", "[MASKED]")  # rebind-ok: exercise a guardrail that mutates the input list in place
                    return inputs
                return {**inputs, "texts": [t.replace("world", "[MASKED]") for t in texts]}

        return MaskWorld(guardrail_name="test-mask")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("in_place", [False, True], ids=["new-list", "in-place"])
    async def test_deliver_ended_stream_rewrites_syncs_all_stream_events(self, in_place: bool) -> None:
        handler = OpenAIResponsesHandler()
        events = self._ended_stream_events()

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(in_place=in_place),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert events[0]["delta"] == "hello [MASKED]"
        assert events[1]["delta"] == ""
        assert events[2]["text"] == "hello [MASKED]"
        assert events[3]["part"]["text"] == "hello [MASKED]"
        assert events[4]["item"]["content"][0]["text"] == "hello [MASKED]"
        assert events[5]["response"]["output"][0]["content"][0]["text"] == "hello [MASKED]"

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_syncs_events_that_forward_their_fields(self):
        handler: Final = OpenAIResponsesHandler()
        plain_events: Final = self._ended_stream_events()
        forwarded_delta: Final = AttributeForwarder(plain_events[0])
        events: Final = [forwarded_delta, *plain_events[1:]]

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert forwarded_delta.delta == "hello [MASKED]"

    @staticmethod
    def _ended_function_call_stream_events() -> List[dict]:
        def item(arguments: str, status: str) -> dict:
            return {
                "type": "function_call",
                "id": "fc_123",
                "call_id": "call_123",
                "name": "lookup_fruit",
                "arguments": arguments,
                "status": status,
            }

        return [
            {"type": "response.output_item.added", "output_index": 0, "item": item("", "in_progress")},
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_123",
                "output_index": 0,
                "delta": '{"fruit":',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_123",
                "output_index": 0,
                "delta": ' "persimmon"}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_123",
                "output_index": 0,
                "arguments": '{"fruit": "persimmon"}',
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item('{"fruit": "persimmon"}', "completed"),
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "created_at": 1,
                    "model": "gpt-4o",
                    "output": [item('{"fruit": "persimmon"}', "completed")],
                    "status": "completed",
                },
            },
        ]

    @staticmethod
    def _argument_masking_guardrail() -> CustomGuardrail:
        class MaskArguments(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                tool_calls = [
                    {**tool_call, "function": {**tool_call["function"], "arguments": '{"fruit": "[MASKED]"}'}}
                    for tool_call in inputs.get("tool_calls", [])
                ]
                return {**inputs, "tool_calls": tool_calls}

        return MaskArguments(guardrail_name="test-mask-arguments")

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_syncs_function_call_events(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_function_call_stream_events()

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert events[0]["item"]["arguments"] == ""
        assert events[1]["delta"] == '{"fruit": "[MASKED]"}'
        assert events[2]["delta"] == ""
        assert events[3]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[4]["item"]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[5]["response"]["output"][0]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[5]["response"]["output"][0]["name"] == "lookup_fruit"

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_syncs_typed_function_call_events(self):
        from litellm.types.llms.openai import (
            FunctionCallArgumentsDeltaEvent,
            FunctionCallArgumentsDoneEvent,
            OutputItemAddedEvent,
            OutputItemDoneEvent,
            ResponseCompletedEvent,
            ResponsesAPIResponse,
        )

        handler = OpenAIResponsesHandler()
        typed_events: List[Any] = [
            model.model_validate(event)
            for model, event in zip(
                (
                    OutputItemAddedEvent,
                    FunctionCallArgumentsDeltaEvent,
                    FunctionCallArgumentsDeltaEvent,
                    FunctionCallArgumentsDoneEvent,
                    OutputItemDoneEvent,
                    ResponseCompletedEvent,
                ),
                self._ended_function_call_stream_events(),
            )
        ]
        completed_event = typed_events[5]
        assert isinstance(completed_event, ResponseCompletedEvent)
        assert isinstance(completed_event.response, ResponsesAPIResponse)
        assert isinstance(completed_event.response.output[0], ResponseFunctionToolCall)

        await handler.process_output_streaming_response(
            responses_so_far=typed_events,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert typed_events[1].delta == '{"fruit": "[MASKED]"}'
        assert typed_events[2].delta == ""
        assert typed_events[3].arguments == '{"fruit": "[MASKED]"}'
        assert typed_events[4].item.arguments == '{"fruit": "[MASKED]"}'
        assert completed_event.response.output[0].arguments == '{"fruit": "[MASKED]"}'
        assert completed_event.response.output[0].name == "lookup_fruit"

    @staticmethod
    def _ended_custom_tool_call_stream_events() -> List[dict]:
        def item(input_text: str, status: str) -> dict:
            return {**CUSTOM_TOOL_CALL_ITEM, "input": input_text, "status": status}

        return [
            {"type": "response.output_item.added", "output_index": 0, "item": item("", "in_progress")},
            {"type": "response.custom_tool_call_input.delta", "item_id": "ctc_1", "output_index": 0, "delta": "echo "},
            {
                "type": "response.custom_tool_call_input.delta",
                "item_id": "ctc_1",
                "output_index": 0,
                "delta": "persimmon",
            },
            {
                "type": "response.custom_tool_call_input.done",
                "item_id": "ctc_1",
                "output_index": 0,
                "input": "echo persimmon",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": item("echo persimmon", "completed")},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "created_at": 1,
                    "model": "gpt-5.6",
                    "output": [item("echo persimmon", "completed")],
                    "status": "completed",
                },
            },
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_syncs_custom_tool_call_events(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_custom_tool_call_stream_events()

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert events[0]["item"]["input"] == ""
        assert events[1]["delta"] == "echo [MASKED]"
        assert events[2]["delta"] == ""
        assert events[3]["input"] == "echo [MASKED]"
        assert events[4]["item"]["input"] == "echo [MASKED]"
        assert events[5]["response"]["output"][0]["input"] == "echo [MASKED]"
        assert events[5]["response"]["output"][0]["name"] == "exec"
        assert "arguments" not in events[5]["response"]["output"][0]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_keep_a_nameless_custom_tool_call_nameless(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_custom_tool_call_stream_events()
        items = [events[0]["item"], events[4]["item"], events[5]["response"]["output"][0]]
        for item in items:
            del item["name"]

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert events[3]["input"] == "echo [MASKED]"
        assert events[5]["response"]["output"][0]["input"] == "echo [MASKED]"
        assert all("name" not in item for item in items)

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_syncs_typed_custom_tool_call_events(self):
        from litellm.types.llms.openai import (
            OutputItemAddedEvent,
            OutputItemDoneEvent,
            ResponseCompletedEvent,
        )

        handler = OpenAIResponsesHandler()
        typed_events: List[BaseModel] = [
            model.model_validate({**event, "sequence_number": sequence_number})
            for sequence_number, (model, event) in enumerate(
                zip(
                    (
                        OutputItemAddedEvent,
                        ResponseCustomToolCallInputDeltaEvent,
                        ResponseCustomToolCallInputDeltaEvent,
                        ResponseCustomToolCallInputDoneEvent,
                        OutputItemDoneEvent,
                        ResponseCompletedEvent,
                    ),
                    self._ended_custom_tool_call_stream_events(),
                )
            )
        ]
        completed_event = typed_events[5]
        assert isinstance(completed_event.response.output[0], CustomToolCallOutputItem)

        await handler.process_output_streaming_response(
            responses_so_far=typed_events,
            guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert typed_events[1].delta == "echo [MASKED]"
        assert typed_events[2].delta == ""
        assert typed_events[3].input == "echo [MASKED]"
        assert typed_events[4].item.input == "echo [MASKED]"
        assert completed_event.response.output[0].input == "echo [MASKED]"
        assert completed_event.response.output[0].name == "exec"

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_a_tool_search_call(self):
        from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject
        from litellm.types.llms.openai import (
            OutputItemAddedEvent,
            OutputItemDoneEvent,
            ResponseCompletedEvent,
            ResponsesAPIStreamEvents,
        )

        def search_call(arguments: str, status: Literal["in_progress", "completed"]) -> OutputToolSearchCall:
            return build_tool_search_call("srvtoolu_1", arguments, status)

        handler = OpenAIResponsesHandler()
        added = OutputItemAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            output_index=0,
            item=BaseLiteLLMOpenAIResponseObject(**search_call("", "in_progress").model_dump()),
        )
        done = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            sequence_number=2,
            item=BaseLiteLLMOpenAIResponseObject(**search_call('{"query": "persimmon"}', "completed").model_dump()),
        )
        completed = ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=ResponsesAPIResponse(
                id="resp_1",
                created_at=1,
                model="claude-sonnet-5-5",
                object="response",
                status="completed",
                output=[search_call('{"query": "persimmon"}', "completed")],
            ),
        )

        await handler.process_output_streaming_response(
            responses_so_far=[added, done, completed],
            guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert added.item.model_dump()["arguments"] == {}
        assert done.item.model_dump()["arguments"] == {"query": "[MASKED]"}
        assert isinstance(completed.response.output[0], OutputToolSearchCall)
        assert completed.response.output[0].arguments == {"query": "[MASKED]"}
        assert "name" not in done.item.model_dump()

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_scans_and_rewrites_claude_web_calls_but_not_native_search(self):
        from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject
        from litellm.types.llms.openai import (
            OutputItemAddedEvent,
            OutputItemDoneEvent,
            ResponseCompletedEvent,
            ResponsesAPIStreamEvents,
        )

        items: Final = _claude_web_calls_and_a_native_search()
        added: Final = [
            OutputItemAddedEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                output_index=index,
                item=BaseLiteLLMOpenAIResponseObject(**{**item.model_dump(), "action": None}),
            )
            for index, item in enumerate(items)
        ]
        done: Final = [
            OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=index,
                sequence_number=index + 3,
                item=BaseLiteLLMOpenAIResponseObject(**item.model_dump()),
            )
            for index, item in enumerate(items)
        ]
        completed: Final = ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=ResponsesAPIResponse(
                id="resp_1",
                created_at=1,
                model="claude-sonnet-5-5",
                object="response",
                status="completed",
                output=_claude_web_calls_and_a_native_search(),
            ),
        )
        guardrail: Final = RecordingPersimmonMaskingGuardrail(guardrail_name="mask")

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[*added, *done, completed],
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert sorted(guardrail.seen_tool_calls) == [
            ("web_fetch", '{"url": "https://persimmon.example"}'),
            ("web_search", '{"query": "persimmon"}'),
        ]
        assert [event.item.model_dump()["action"] for event in added] == [None, None, None]
        assert _web_call_actions([event.item for event in done]) == _MASKED_WEB_CALL_ACTIONS
        assert _web_call_actions(completed.response.output) == _MASKED_WEB_CALL_ACTIONS

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_dict_shaped_claude_web_calls_but_not_native_search(self):
        items: Final = [item.model_dump() for item in _claude_web_calls_and_a_native_search()]
        done: Final = [
            {"type": "response.output_item.done", "output_index": index, "item": dict(item)}
            for index, item in enumerate(items)
        ]
        completed: Final = {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "claude-sonnet-5-5",
                "status": "completed",
                "output": [dict(item) for item in items],
            },
        }
        guardrail: Final = RecordingPersimmonMaskingGuardrail(guardrail_name="mask")

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[*done, completed],
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert sorted(guardrail.seen_tool_calls) == [
            ("web_fetch", '{"url": "https://persimmon.example"}'),
            ("web_search", '{"query": "persimmon"}'),
        ]
        assert _web_call_actions([event["item"] for event in done]) == _MASKED_WEB_CALL_ACTIONS
        assert _web_call_actions(completed["response"]["output"]) == _MASKED_WEB_CALL_ACTIONS

    @pytest.mark.asyncio
    async def test_streaming_output_item_done_reports_a_claude_web_search_call(self):
        from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject
        from litellm.types.llms.openai import OutputItemDoneEvent, ResponsesAPIStreamEvents

        done: Final = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            sequence_number=1,
            item=BaseLiteLLMOpenAIResponseObject(
                **build_web_search_call("srvtoolu_1", {"query": "persimmon"}, None, "completed").model_dump()
            ),
        )
        guardrail: Final = RecordingPersimmonMaskingGuardrail(guardrail_name="mask")

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[done],
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert guardrail.seen_tool_calls == [("web_search", '{"query": "persimmon"}')]

    @pytest.mark.asyncio
    async def test_streaming_output_item_done_reports_a_gemini_web_search_call(self):
        from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject
        from litellm.types.llms.openai import OutputItemDoneEvent, ResponsesAPIStreamEvents

        done: Final = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            sequence_number=1,
            item=BaseLiteLLMOpenAIResponseObject(**gemini_web_search_calls("resp_1", ["persimmon"])[0].model_dump()),
        )
        guardrail: Final = RecordingPersimmonMaskingGuardrail(guardrail_name="mask")

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[done],
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert guardrail.seen_tool_calls == [("web_search", '{"query": "persimmon"}')]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_a_native_tool_search_call_that_has_no_call_id(self):
        def search_call(arguments: dict, status: str) -> dict:
            return {
                "type": "tool_search_call",
                "id": "tsc_1",
                "call_id": None,
                "arguments": arguments,
                "execution": "server",
                "status": status,
            }

        def function_call(arguments: str, status: str) -> dict:
            return {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "lookup_fruit",
                "arguments": arguments,
                "status": status,
            }

        handler = OpenAIResponsesHandler()
        events = [
            {"type": "response.output_item.added", "output_index": 0, "item": search_call({}, "in_progress")},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": search_call({"paths": ["persimmon"]}, "completed"),
            },
            {"type": "response.output_item.added", "output_index": 1, "item": function_call("", "in_progress")},
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '{"fruit": "persimmon"}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_1",
                "output_index": 1,
                "arguments": '{"fruit": "persimmon"}',
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": function_call('{"fruit": "persimmon"}', "completed"),
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "gpt-5.6",
                    "output": [
                        search_call({"paths": ["persimmon"]}, "completed"),
                        function_call('{"fruit": "persimmon"}', "completed"),
                    ],
                },
            },
        ]

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert events[1]["item"]["arguments"] == {"paths": ["[MASKED]"]}
        assert events[3]["delta"] == '{"fruit": "[MASKED]"}'
        assert events[4]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[5]["item"]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[6]["response"]["output"][0]["arguments"] == {"paths": ["[MASKED]"]}
        assert events[6]["response"]["output"][1]["arguments"] == '{"fruit": "[MASKED]"}'

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_custom_tool_call_rewrite_without_matching_events_fails_closed(self):
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        handler = OpenAIResponsesHandler()
        events = self._ended_custom_tool_call_stream_events()
        events[5]["response"]["output"] = [{**events[5]["response"]["output"][0], "call_id": "call_999"}]

        with pytest.raises(UndeliverableStreamRewrite) as undeliverable:
            await handler.process_output_streaming_response(
                responses_so_far=events,
                guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
                litellm_logging_obj=None,
                deliver_ended_stream_rewrites=True,
            )
        assert undeliverable.value.reason == "no stream event carries the rewritten call_id call_999"

    @pytest.mark.asyncio
    async def test_masking_guardrail_hides_a_faked_custom_tool_call_input_from_every_event(self):
        from litellm.responses.streaming_iterator import build_synthetic_response_events

        events: Final = list(
            build_synthetic_response_events(
                transformed=ResponsesAPIResponse(
                    id="resp_faked",
                    created_at=0,
                    status="completed",
                    model="gpt-6-luna",
                    object="response",
                    output=[CUSTOM_TOOL_CALL_ITEM],
                ),
                logging_obj=None,
                chunk_size=5,
            )
        )

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=PersimmonMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        sent: Final = "".join(event.model_dump_json() for event in events)
        assert "persimmon" not in sent
        assert "echo [MASKED]" in sent

    @staticmethod
    def _bridged_function_call_stream_events() -> List[dict]:
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": []}
        text = {"type": "output_text", "text": "Looking that up", "annotations": []}
        message = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [text]}

        def function_call(arguments: str, status: str) -> dict:
            return {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "lookup_fruit",
                "arguments": arguments,
                "status": status,
            }

        return [
            {"type": "response.output_item.added", "output_index": 0, "item": dict(reasoning)},
            {"type": "response.output_item.done", "output_index": 0, "item": dict(reasoning)},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**message, "status": "in_progress", "content": []},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "Looking that up",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": {**message, "content": [dict(text)]}},
            {"type": "response.output_item.added", "output_index": 1, "item": function_call("", "in_progress")},
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '{"fruit":',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": ' "persimmon"}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_1",
                "output_index": 1,
                "arguments": '{"fruit": "persimmon"}',
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": function_call('{"fruit": "persimmon"}', "completed"),
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "claude-haiku-4-5",
                    "output": [
                        dict(reasoning),
                        {**message, "content": [dict(text)]},
                        function_call('{"fruit": "persimmon"}', "completed"),
                    ],
                },
            },
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_keys_bridged_function_call_events_by_call_id(self):
        handler = OpenAIResponsesHandler()
        events = self._bridged_function_call_stream_events()

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert events[6]["delta"] == '{"fruit": "[MASKED]"}'
        assert events[7]["delta"] == ""
        assert events[8]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[5]["item"]["name"] == "lookup_fruit"
        assert events[9]["item"]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[10]["response"]["output"][2]["arguments"] == '{"fruit": "[MASKED]"}'
        assert events[3]["delta"] == "Looking that up"
        assert events[4]["item"]["content"][0]["text"] == "Looking that up"
        assert events[10]["response"]["output"][1]["content"][0]["text"] == "Looking that up"
        assert events[1]["item"] == {"type": "reasoning", "id": "rs_1", "summary": []}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mismatch", "expected_reason"),
        [
            ("orphan_call_id", "no stream event carries the rewritten call_id call_999"),
            ("duplicate_call_id", "the stream's tool call items repeat a call_id"),
            ("missing_call_id", "1 of the stream's 1 tool call items carry no call_id"),
            (
                "unknown_argument_item_id",
                "a tool call argument event names an item_id that no output_item event introduced",
            ),
        ],
    )
    async def test_deliver_ended_stream_function_call_rewrite_without_matching_events_fails_closed(
        self, mismatch, expected_reason
    ):
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        handler = OpenAIResponsesHandler()
        events = self._ended_function_call_stream_events()
        envelope_item = events[5]["response"]["output"][0]
        if mismatch == "orphan_call_id":
            events[5]["response"]["output"] = [{**envelope_item, "call_id": "call_999"}]
        elif mismatch == "duplicate_call_id":
            events[5]["response"]["output"] = [dict(envelope_item), dict(envelope_item)]
        elif mismatch == "missing_call_id":
            events[5]["response"]["output"] = [{key: value for key, value in envelope_item.items() if key != "call_id"}]
        else:
            events[1]["item_id"] = "fc_unknown"

        with pytest.raises(UndeliverableStreamRewrite) as undeliverable:
            await handler.process_output_streaming_response(
                responses_so_far=events,
                guardrail_to_apply=self._argument_masking_guardrail(),
                litellm_logging_obj=None,
                deliver_ended_stream_rewrites=True,
            )
        assert undeliverable.value.reason == expected_reason
        assert str(undeliverable.value).endswith(f"cannot be written back to the stream: {expected_reason}")

    @pytest.mark.asyncio
    async def test_ended_stream_function_call_rewrite_leaves_events_untouched_by_default(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_function_call_stream_events()

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._argument_masking_guardrail(),
            litellm_logging_obj=None,
        )

        assert events[1]["delta"] == '{"fruit":'
        assert events[3]["arguments"] == '{"fruit": "persimmon"}'
        assert events[5]["response"]["output"][0]["arguments"] == '{"fruit": "persimmon"}'

    @pytest.mark.asyncio
    @pytest.mark.parametrize("terminal_type", ["response.incomplete", "response.failed"])
    async def test_deliver_ended_stream_rewrites_syncs_non_completed_terminals(self, terminal_type):
        handler = OpenAIResponsesHandler()
        events = self._ended_stream_events()
        events[-1]["type"] = terminal_type
        events[-1]["response"]["status"] = terminal_type.split(".")[-1]

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert events[0]["delta"] == "hello [MASKED]"
        assert events[1]["delta"] == ""
        assert events[2]["text"] == "hello [MASKED]"
        assert events[3]["part"]["text"] == "hello [MASKED]"
        assert events[4]["item"]["content"][0]["text"] == "hello [MASKED]"
        assert events[5]["response"]["output"][0]["content"][0]["text"] == "hello [MASKED]"

    @pytest.mark.asyncio
    async def test_fallback_rewrite_with_delivery_expected_lands_in_the_delta_and_done_events(self):
        handler = OpenAIResponsesHandler()
        events = [
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hello "},
            {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "hello world"},
        ]

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert events[0]["delta"] == "hello [MASKED]"
        assert events[1]["text"] == "hello [MASKED]"

    @pytest.mark.asyncio
    async def test_fallback_delta_only_rewrite_with_delivery_expected_spreads_over_the_deltas(self):
        handler = OpenAIResponsesHandler()
        events = [
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hello "},
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "world"},
        ]

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert [event["delta"] for event in events] == ["hello [MASKED]", ""]

    @pytest.mark.asyncio
    async def test_fallback_rewrite_across_parts_lands_whole_on_the_first_part(self):
        handler = OpenAIResponsesHandler()
        events = [
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hello "},
            {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "hello "},
            {"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "wor"},
            {"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "ld"},
        ]
        guardrail = MockRecordingGuardrail(guardrail_name="test")

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )
        assert [inputs.get("texts") for inputs in guardrail.seen_inputs] == [["hello world"]]

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert events[0]["delta"] == "hello [MASKED]"
        assert events[1]["text"] == "hello [MASKED]"
        assert [event["delta"] for event in events[2:]] == ["", ""]

    @pytest.mark.asyncio
    async def test_fallback_rewrite_over_an_unplaceable_scanned_event_fails_open(self):
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        handler = OpenAIResponsesHandler()
        events = [
            {
                "type": "response.code_interpreter_call_code.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "hello ",
            },
            {"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "world"},
        ]

        with pytest.raises(UndeliverableStreamRewrite):
            await handler.process_output_streaming_response(
                responses_so_far=events,
                guardrail_to_apply=self._masking_guardrail(),
                litellm_logging_obj=None,
                deliver_ended_stream_rewrites=True,
            )
        assert [event["delta"] for event in events] == ["hello ", "world"]

    @pytest.mark.asyncio
    async def test_output_item_done_last_rewrite_with_delivery_expected_syncs_every_text_event(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_stream_events()[:-1]

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert events[0]["delta"] == "hello [MASKED]"
        assert events[1]["delta"] == ""
        assert events[2]["text"] == "hello [MASKED]"
        assert events[3]["part"]["text"] == "hello [MASKED]"
        assert events[4]["item"]["content"][0]["text"] == "hello [MASKED]"

    @pytest.mark.asyncio
    async def test_output_item_done_last_scans_text_with_delivery_expected(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_stream_events()[:-1]
        guardrail = MockRecordingGuardrail(guardrail_name="test")

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is events
        assert [inputs.get("texts") for inputs in guardrail.seen_inputs] == [["hello world"]]

    @pytest.mark.asyncio
    async def test_output_item_done_last_without_delivery_expected_skips_text(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_stream_events()[:-1]
        guardrail = MockRecordingGuardrail(guardrail_name="test")

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert result is events
        assert guardrail.seen_inputs == []

    @pytest.mark.asyncio
    async def test_fallback_rewrite_without_delivery_expected_does_not_raise(self):
        handler = OpenAIResponsesHandler()
        events = [
            {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "hello world"},
        ]

        result = await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
        )

        assert result is events

    @pytest.mark.asyncio
    async def test_ended_stream_rewrite_leaves_delta_events_untouched_by_default(self):
        handler = OpenAIResponsesHandler()
        events = self._ended_stream_events()

        await handler.process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._masking_guardrail(),
            litellm_logging_obj=None,
        )

        assert events[0]["delta"] == "hello "
        assert events[1]["delta"] == "world"
        assert events[2]["text"] == "hello world"
        assert events[5]["response"]["output"][0]["content"][0]["text"] == "hello [MASKED]"

    @pytest.mark.asyncio
    async def test_failed_stream_scans_delta_text(self):
        """A stream ending in response.failed has text only in delta events; the
        fallback scan must assemble and scan it instead of skipping on an empty string."""
        handler = OpenAIResponsesHandler()
        guardrail = MockRecordingGuardrail(guardrail_name="test")

        responses_so_far = [
            {"type": "response.created", "response": {"id": "resp_123"}},
            {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_123"}},
            {
                "type": "response.output_text.delta",
                "item_id": "msg_123",
                "output_index": 0,
                "content_index": 0,
                "delta": "Hello",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_123",
                "output_index": 0,
                "content_index": 0,
                "delta": " world",
            },
            {"type": "response.failed", "response": {"id": "resp_123", "status": "failed"}},
        ]

        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert result == responses_so_far
        assert [inputs.get("texts") for inputs in guardrail.seen_inputs] == [["Hello world"]]

    def test_get_streaming_string_so_far_prefers_done_text_over_deltas(self):
        """The done event repeats the whole part, so deltas must not be double counted;
        a part with no done event yet still contributes its joined deltas."""
        handler = OpenAIResponsesHandler()

        events = [
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "Hello",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": " world",
            },
            {
                "type": "response.output_text.done",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "text": "Hello world",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_2",
                "output_index": 1,
                "content_index": 0,
                "delta": "; unfinished",
            },
        ]

        assert handler.get_streaming_string_so_far(events) == "Hello world; unfinished"


class TestGetStructuredMessages:
    """Test the get_structured_messages method for Responses API handler."""

    def test_should_convert_string_input_to_messages(self):
        """Test that a simple string input is converted to OpenAI messages."""
        handler = OpenAIResponsesHandler()
        data = {"input": "What is the capital of France?"}
        result = handler.get_structured_messages(data)
        assert result is not None
        assert len(result) >= 1
        found_user = False
        for msg in result:
            if isinstance(msg, dict) and msg.get("role") == "user":
                found_user = True
                break
        assert found_user, f"Expected a user message, got: {result}"

    def test_should_convert_list_input_to_messages(self):
        """Test that list input (ResponseInputParam) is converted to OpenAI messages."""
        handler = OpenAIResponsesHandler()
        data = {
            "input": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
        }
        result = handler.get_structured_messages(data)
        assert result is not None
        assert len(result) >= 3

    def test_should_include_instructions_as_system_message(self):
        """Test that instructions are included as a system message."""
        handler = OpenAIResponsesHandler()
        data = {
            "input": "Roll a d20",
            "instructions": "You are a helpful dungeon master.",
        }
        result = handler.get_structured_messages(data)
        assert result is not None
        has_system = any(isinstance(msg, dict) and msg.get("role") == "system" for msg in result)
        assert has_system, f"Expected system message from instructions, got: {result}"

    def test_should_return_none_when_no_input(self):
        """Test that None is returned when input key is missing."""
        handler = OpenAIResponsesHandler()
        data = {"model": "gpt-4o"}
        result = handler.get_structured_messages(data)
        assert result is None

    def test_should_return_none_for_none_input(self):
        """Test that None is returned when input is explicitly None."""
        handler = OpenAIResponsesHandler()
        data = {"input": None}
        result = handler.get_structured_messages(data)
        assert result is None

    def test_should_show_the_tool_call_this_worker_cached_for_a_tool_output(
        self, call_id_this_worker_served_with_ssn_arguments: str
    ) -> None:
        call_id: Final = call_id_this_worker_served_with_ssn_arguments

        messages: Final = OpenAIResponsesHandler().get_structured_messages(_orphan_tool_output_request(call_id))

        assert messages is not None
        assert [message["role"] for message in messages] == ["assistant", "tool", "user"]
        assert [(call["id"], call["function"]["arguments"]) for call in messages[0]["tool_calls"]] == [
            (call_id, SSN_LOOKUP_ARGUMENTS)
        ]

    def test_should_return_none_for_a_moderation_style_list_of_strings(self):
        handler = OpenAIResponsesHandler()
        data = {"model": "omni-moderation-latest", "input": ["safe text", "more safe text"]}
        assert handler.get_structured_messages(data) is None

    def test_should_keep_an_image_item_replayed_with_an_sdk_compaction_item(self):
        handler = OpenAIResponsesHandler()
        image_url = "https://example.com/cat.png"
        data = {
            "model": "gpt-5.5",
            "input": [
                ResponseCompactionItem(type="compaction", id="cmp_1", encrypted_content="abc"),
                {"role": "user", "content": [{"type": "input_image", "image_url": image_url}]},
            ],
        }
        result = handler.get_structured_messages(data)
        assert result is not None
        assert image_url in json.dumps(result)


class ToolAppendingGuardrail(CustomGuardrail):
    """Guardrail that appends a new function tool, mimicking a guardrail that
    injects a retrieval/recovery tool the model can later call."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        tools = list(inputs.get("tools") or [])
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "injected_tool",
                    "description": "injected by guardrail",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        )
        inputs["tools"] = tools
        return inputs


class TestOpenAIResponsesHandlerToolInjection:
    """A tool a guardrail injects must survive the write-back to Responses format."""

    def test_merge_keeps_guardrail_appended_tool(self):
        """merge_guardrailed_tools must not drop the extra appended tool."""
        original = [{"type": "function", "name": "a"}]
        groups = [form.chat_tools for form in LiteLLMCompletionResponsesConfig.responses_tools_to_chat_forms(original)]
        guardrailed = [
            *groups[0],
            {"type": "function", "function": {"name": "b", "description": "", "parameters": {"type": "object"}}},
        ]
        merged = merge_guardrailed_tools(original, groups, guardrailed)
        assert [t["name"] for t in merged] == ["a", "b"]

    @pytest.mark.asyncio
    async def test_injected_tool_survives_when_request_already_has_tools(self):
        """Regression: the merge dropped the injected tool whenever the request
        already carried tools, so the model never saw it."""
        handler = OpenAIResponsesHandler()
        guardrail = ToolAppendingGuardrail(guardrail_name="test")

        data = {
            "input": [{"role": "user", "content": "hi", "type": "message"}],
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "model": "gpt-4",
        }

        result = await handler.process_input_messages(data, guardrail)

        names = [t.get("name") for t in result["tools"]]
        assert "get_weather" in names
        assert "injected_tool" in names


COMPRESSED_MARKER = "[compressed document; retrieve the full text with hash=b573993006976af767214fac]"


class StructuredRewriteGuardrail(CustomGuardrail):
    """Guardrail that rewrites whole messages via structured_messages and leaves
    texts untouched, the way message-compressing guardrails do."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        messages = list(inputs.get("structured_messages") or [])
        first_user = next(i for i, m in enumerate(messages) if m.get("role") == "user")
        rewritten = [{**m, "content": COMPRESSED_MARKER} if i == first_user else m for i, m in enumerate(messages)]
        return {**inputs, "structured_messages": rewritten}


class ScopedRowsFullCoverageGuardrail(StructuredRewriteGuardrail):
    """Claims its structured_messages span the whole request but, like CrowdStrike AIDR on a
    Responses body (no `messages` to rebuild from), only ever returns the scoped rows it was given."""

    def structured_messages_cover_full_request(self) -> bool:
        return True


class RebuildingFullCoverageGuardrail(CustomGuardrail):
    """Claims full coverage and honours it: rebuilds every conversation row from the raw request,
    compressing the first user turn, the way CrowdStrike AIDR does on a chat body."""

    def structured_messages_cover_full_request(self) -> bool:
        return True

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        raw_input = request_data["input"]
        assert isinstance(raw_input, list)
        full: list[dict[str, object]] = [{"role": "system", "content": request_data["instructions"]}, *raw_input]
        first_user = next(i for i, m in enumerate(full) if m.get("role") == "user")
        rewritten = [{**m, "content": COMPRESSED_MARKER} if i == first_user else m for i, m in enumerate(full)]
        return {**inputs, "structured_messages": rewritten}


class ToolOutputRewriteGuardrail(CustomGuardrail):
    """Guardrail that compresses the first tool-result row, the way Headroom does."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        messages = list(inputs.get("structured_messages") or [])
        first_tool = next(i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "tool")
        rewritten = [{**m, "content": COMPRESSED_MARKER} if i == first_tool else m for i, m in enumerate(messages)]
        return {**inputs, "structured_messages": rewritten}


class DroppingRewriteGuardrail(CustomGuardrail):
    """Guardrail that rewrites the first user row and drops the last row, so the
    rewrite can only land through the full-conversion fallback."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        messages = list(inputs.get("structured_messages") or [])
        first_user = next(i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user")
        rewritten = [{**m, "content": COMPRESSED_MARKER} if i == first_user else m for i, m in enumerate(messages)]
        return {**inputs, "structured_messages": rewritten[:-1]}


def _texts(item: dict) -> list[str]:
    content = item.get("content")
    if isinstance(content, str):
        return [content]
    return [part["text"] for part in content]


class TestStructuredMessagesWriteBack:
    """A guardrail's structured_messages rewrite must land in the Responses request,
    not only the per-text mapping the chat handler shares with it."""

    @pytest.mark.asyncio
    async def test_list_input_gets_rewritten_messages_and_keeps_instructions(self):
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [
                {"role": "user", "content": "memo " * 400},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert result["instructions"] == "Answer from the memo only."
        user_items = [item for item in result["input"] if item.get("role") == "user"]
        assert [_texts(item) for item in user_items] == [[COMPRESSED_MARKER], ["What is the codename?"]]
        assert not any(item.get("role") == "system" for item in result["input"])
        assert _texts(next(item for item in result["input"] if item.get("role") == "assistant")) == ["Understood."]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("guardrail", "request_text", "result_text"),
        [
            (StructuredRewriteGuardrail(), COMPRESSED_MARKER, "three results"),
            (ToolOutputRewriteGuardrail(), "look it up", COMPRESSED_MARKER),
        ],
        ids=["another-row", "its-result"],
    )
    async def test_an_earlier_mcp_call_stays_an_mcp_call_when_a_row_is_rewritten(
        self, guardrail: CustomGuardrail, request_text: str, result_text: str
    ) -> None:
        call: Final = {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "search", "arguments": "{}"}
        reply: Final = {"role": "assistant", "content": "Found three."}
        data: Final = {
            "model": "gpt-5.6",
            "input": [{"role": "user", "content": "look it up"}, {**call, "output": "three results"}, reply],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["input"] == [{"role": "user", "content": request_text}, {**call, "output": result_text}, reply]

    @pytest.mark.asyncio
    async def test_an_earlier_mcp_call_stays_an_mcp_call_when_the_message_before_it_is_rewritten(self) -> None:
        call: Final = {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "search", "arguments": "{}"}
        data: Final = {
            "model": "gpt-5.6",
            "input": [
                {"role": "user", "content": "look it up"},
                {"role": "assistant", "content": "Let me check."},
                {**call, "output": "three results"},
                {"role": "user", "content": "thanks"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, AssistantRewriteGuardrail())

        assert result["input"] == [
            {"role": "user", "content": "look it up"},
            {"role": "assistant", "content": COMPRESSED_MARKER},
            {**call, "output": "three results"},
            {"role": "user", "content": "thanks"},
        ]

    @pytest.mark.asyncio
    async def test_rows_handed_back_unchanged_leave_reasoning_and_an_mcp_call_as_sent(self) -> None:
        sent: Final = [
            {"role": "user", "content": "look it up"},
            {"role": "assistant", "content": "Let me check."},
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
            {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "f", "arguments": "{}", "output": "x"},
            {"role": "user", "content": "thanks"},
        ]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {"model": "gpt-5.6", "input": copy.deepcopy(sent)}, RowsCopyingGuardrail()
        )

        assert result["input"] == sent

    @pytest.mark.asyncio
    async def test_mcp_call_arguments_masked_in_rows_are_written_to_the_mcp_call(self) -> None:
        call: Final = {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "search", "output": "ok"}
        data: Final = {
            "model": "gpt-5.6",
            "input": [
                {"role": "user", "content": "look it up"},
                {**call, "arguments": '{"q": "persimmon"}'},
                {"role": "user", "content": "thanks"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, RowArgumentsMaskingGuardrail())

        assert result["input"][1] == {**call, "arguments": '{"q": "[MASKED]"}'}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("arguments", "written"),
        [('{"q": "look"}', '{"q": "look"}'), ('{"q": "persimmon"}', '{"q": "[MASKED]"}')],
        ids=["unchanged", "masked"],
    )
    async def test_mcp_call_arguments_handed_back_in_rows_as_an_object_are_written_as_text(
        self, arguments: str, written: str
    ) -> None:
        call: Final = {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "search", "output": "ok"}
        data: Final = {
            "model": "gpt-5.6",
            "input": [
                {"role": "user", "content": "look it up"},
                {**call, "arguments": arguments},
                {"role": "user", "content": "thanks"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, RowArgumentsAsObjectsGuardrail())

        assert result["input"][1] == {**call, "arguments": written}

    @pytest.mark.asyncio
    async def test_a_function_call_keyed_by_the_id_of_an_mcp_call_keeps_its_own_masking(self) -> None:
        data: Final = {
            "model": "gpt-5.6",
            "input": [
                {"role": "user", "content": "look it up"},
                {
                    "type": "mcp_call",
                    "id": "call_1",
                    "server_label": "docs",
                    "name": "f",
                    "arguments": "{}",
                    "output": "ok",
                },
                {"type": "function_call", "id": "call_1", "name": "pay", "arguments": '{"note": "persimmon"}'},
                {"role": "user", "content": "thanks"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, RowArgumentsMaskingGuardrail())

        assert [(item.get("name"), item.get("arguments")) for item in result["input"] if item.get("name")] == [
            ("f", "{}"),
            ("pay", '{"note": "[MASKED]"}'),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_ids", [(None, None), ("mcp_1", "mcp_1")], ids=["no-id", "shared-id"])
    async def test_mcp_calls_without_an_id_of_their_own_stay_mcp_calls_when_a_row_is_rewritten(
        self, call_ids: tuple[str | None, str | None]
    ) -> None:
        calls: Final = [
            {
                "type": "mcp_call",
                **({"id": call_id} if call_id else {}),
                "server_label": "docs",
                "name": "f",
                "output": "ok",
            }
            for call_id in call_ids
        ]
        data: Final = {
            "model": "gpt-5.6",
            "input": [{"role": "user", "content": "look it up"}, *calls, {"role": "user", "content": "persimmon"}],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, RowArgumentsMaskingGuardrail())

        assert result["input"] == [
            {"role": "user", "content": "look it up"},
            *calls,
            {"role": "user", "content": "[MASKED]"},
        ]

    @pytest.mark.asyncio
    async def test_mcp_calls_without_an_id_of_their_own_carry_the_same_call_id_in_tool_calls_and_rows(self) -> None:
        call: Final = {"type": "mcp_call", "server_label": "docs", "name": "f", "arguments": "{}", "output": "ok"}
        guardrail: Final = MockRecordingGuardrail(guardrail_name="test")
        data: Final = {"model": "gpt-5.6", "input": [{"role": "user", "content": "look it up"}, call, dict(call)]}

        await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        (inputs,) = guardrail.seen_inputs
        row_tool_calls: Final = [row.get("tool_calls") or [] for row in inputs["structured_messages"]]
        row_call_ids: Final = [tool_call["id"] for tool_call in chain.from_iterable(row_tool_calls)]
        assert [tool_call["id"] for tool_call in inputs["tool_calls"]] == row_call_ids
        assert len(set(row_call_ids)) == 2

    @pytest.mark.asyncio
    async def test_a_rebuilt_request_gives_each_mcp_call_without_an_id_its_own_call_id(self) -> None:
        call: Final = {"type": "mcp_call", "server_label": "docs", "name": "f", "arguments": "{}", "output": "ok"}
        data: Final = {
            "model": "gpt-5.6",
            "input": [{"role": "user", "content": "look it up"}, call, call, {"role": "user", "content": "thanks"}],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, DroppingRewriteGuardrail())

        calls: Final = [item["call_id"] for item in result["input"] if item.get("type") == "function_call"]
        outputs: Final = [item["call_id"] for item in result["input"] if item.get("type") == "function_call_output"]
        assert len(set(calls)) == 2 and all(calls) and outputs == calls

    @pytest.mark.asyncio
    async def test_an_mcp_call_a_guardrail_removes_from_its_row_is_handled_like_a_removed_function_call(self) -> None:
        user: Final = {"role": "user", "content": "look it up"}
        mcp: Final = {
            "type": "mcp_call",
            "id": "c1",
            "server_label": "docs",
            "name": "f",
            "arguments": '{"q": "persimmon"}',
            "output": "ok",
        }
        pair: Final = [
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"q": "persimmon"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ]

        from_mcp: Final = await OpenAIResponsesHandler().process_input_messages(
            {"model": "gpt-5.6", "input": [user, mcp, user]}, FlaggedCallRemovingGuardrail()
        )
        from_pair: Final = await OpenAIResponsesHandler().process_input_messages(
            {"model": "gpt-5.6", "input": [user, *pair, user]}, FlaggedCallRemovingGuardrail()
        )

        assert from_mcp["input"] == from_pair["input"]
        assert "persimmon" not in json.dumps(from_mcp["input"])

    @pytest.mark.asyncio
    async def test_a_function_call_sharing_an_mcp_call_id_still_gets_its_own_mask(self) -> None:
        data: Final = {
            "model": "gpt-5.6",
            "input": [
                {"role": "user", "content": "look it up"},
                {"type": "mcp_call", "id": "X", "server_label": "docs", "name": "f", "arguments": "{}", "output": "ok"},
                {"type": "function_call", "call_id": "X", "name": "g", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "X", "output": "persimmon"},
                {"role": "user", "content": "thanks"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, RowArgumentsMaskingGuardrail())

        assert "persimmon" not in json.dumps(result["input"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("content", "output"),
        [([{"type": "text", "text": COMPRESSED_MARKER}], COMPRESSED_MARKER), (None, ""), ([], "")],
        ids=["text-parts", "null", "empty-list"],
    )
    async def test_an_mcp_result_rewritten_as_text_parts_lands_on_the_mcp_call_as_text(
        self, content: object, output: str
    ) -> None:
        reasoning: Final = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"}
        tools: Final = {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "docs", "tools": []}
        call: Final = {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "f", "output": "x"}
        user: Final = {"role": "user", "content": "thanks"}
        data: Final = {
            "model": "gpt-5.6",
            "input": [{"role": "user", "content": "look it up"}, reasoning, tools, call, user],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, ToolRowContentGuardrail(content))

        assert result["input"][1:] == [reasoning, tools, {**call, "output": output}, user]

    @pytest.mark.asyncio
    async def test_string_input_becomes_rewritten_message_list(self):
        handler = OpenAIResponsesHandler()
        data = {"model": "gpt-5.6", "input": "memo " * 400}

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert [_texts(item) for item in result["input"]] == [[COMPRESSED_MARKER]]
        assert "instructions" not in result

    @pytest.mark.asyncio
    async def test_a_rewrite_never_turns_a_resent_gemini_web_search_into_text(self) -> None:
        searches: Final = [
            search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon tree", "fig tree"])
        ]
        data: Final = {
            "model": "gemini/gemini-3.8-flash",
            "input": [
                {"role": "user", "content": "memo " * 400},
                *searches,
                {"role": "assistant", "content": "A fig grows nearby."},
                {"role": "user", "content": "Which fruit?"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, StructuredRewriteGuardrail())

        assert _texts(next(item for item in result["input"] if item.get("role") == "user")) == [COMPRESSED_MARKER]
        assert [item for item in result["input"] if "tree" in str(item) and item not in searches] == []

    @pytest.mark.asyncio
    async def test_rows_the_guardrail_left_alone_keep_their_cache_control_past_the_provider_cap(self):
        handler = OpenAIResponsesHandler()
        ephemeral = {"type": "ephemeral"}
        marked_turns = [{"role": "user", "content": f"turn {index}", "cache_control": ephemeral} for index in range(4)]
        data = {
            "model": "bedrock/us.anthropic.claude-sonnet-4-6",
            "input": [{"role": "user", "content": "memo " * 400, "cache_control": ephemeral}, *marked_turns],
        }

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert _texts(result["input"][0]) == [COMPRESSED_MARKER]
        assert result["input"][1:] == marked_turns

    @pytest.mark.asyncio
    async def test_developer_item_preserved_verbatim_by_row_patch(self):
        handler = OpenAIResponsesHandler()
        developer_item = {"role": "developer", "content": "Always answer in French."}
        data = {
            "model": "gpt-5.6",
            "input": [
                developer_item,
                {"role": "user", "content": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert result["input"][0] is developer_item
        assert developer_item["content"] == "Always answer in French."
        assert _texts(result["input"][1]) == [COMPRESSED_MARKER]
        assert _texts(result["input"][2]) == ["What is the codename?"]

    @pytest.mark.asyncio
    async def test_reasoning_and_function_call_items_survive_tool_output_compression(self):
        handler = OpenAIResponsesHandler()
        reasoning_item = {
            "id": "rs_123",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "gAAAAA-signed-reasoning",
        }
        function_call_item = {
            "id": "fc_123",
            "type": "function_call",
            "call_id": "call_abc",
            "name": "read_document",
            "arguments": '{"path": "memo.txt"}',
            "status": "completed",
        }
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [
                reasoning_item,
                function_call_item,
                {"type": "function_call_output", "call_id": "call_abc", "output": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, ToolOutputRewriteGuardrail())

        assert result["instructions"] == "Answer from the memo only."
        assert result["input"][0] is reasoning_item
        assert reasoning_item["encrypted_content"] == "gAAAAA-signed-reasoning"
        assert result["input"][1] is function_call_item
        assert function_call_item["id"] == "fc_123"
        assert result["input"][2] == {
            "type": "function_call_output",
            "call_id": "call_abc",
            "output": COMPRESSED_MARKER,
        }
        assert result["input"][3] == {"role": "user", "content": "What is the codename?"}

    @pytest.mark.asyncio
    async def test_codex_custom_tool_items_survive_tool_output_compression(self):
        handler = OpenAIResponsesHandler()
        additional_tools_item = {
            "type": "additional_tools",
            "tools": [{"type": "custom", "name": "exec", "description": "Run a JavaScript snippet"}],
        }
        reasoning_item = {
            "id": "rs_456",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "gAAAAA-signed-reasoning",
        }
        custom_tool_call_item = {
            "id": "ctc_456",
            "type": "custom_tool_call",
            "call_id": "call_exec",
            "name": "exec",
            "input": 'const r = await tools.exec_command({"cmd": "cat memo.txt"});\ntext(r.output);',
            "status": "completed",
        }
        data = {
            "model": "gpt-5.6",
            "input": [
                additional_tools_item,
                {"role": "user", "content": "What is the codename?"},
                reasoning_item,
                custom_tool_call_item,
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_exec",
                    "output": [
                        {"type": "input_text", "text": "Script completed\nOutput:\n"},
                        {"type": "input_text", "text": "memo " * 400},
                    ],
                },
            ],
        }

        result = await handler.process_input_messages(data, ToolOutputRewriteGuardrail())

        assert result["input"][0] is additional_tools_item
        assert result["input"][1] == {"role": "user", "content": "What is the codename?"}
        assert result["input"][2] is reasoning_item
        assert result["input"][3] is custom_tool_call_item
        assert result["input"][4]["type"] == "custom_tool_call_output"
        assert result["input"][4]["call_id"] == "call_exec"
        assert COMPRESSED_MARKER in str(result["input"][4]["output"])
        assert len(result["input"]) == 5

    @pytest.mark.asyncio
    async def test_codex_additional_tools_survive_a_rewrite_that_rebuilds_the_input(self):
        additional_tools_item = {
            "type": "additional_tools",
            "role": "developer",
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {}}}],
        }
        function_call_item = {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": '{"cmd":"ls"}'}
        function_call_output_item = {"type": "function_call_output", "call_id": "c1", "output": "a.txt"}
        data = {
            "model": "gpt-5.6",
            "input": [
                additional_tools_item,
                {"role": "user", "content": "run ls"},
                {"role": "assistant", "content": "I will list the files."},
                function_call_item,
                function_call_output_item,
                {"role": "user", "content": "now run pwd"},
            ],
        }

        result = await OpenAIResponsesHandler().process_input_messages(data, AssistantRewriteGuardrail())

        assert result["input"] == [
            additional_tools_item,
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run ls"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": COMPRESSED_MARKER}]},
            function_call_item,
            function_call_output_item,
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "now run pwd"}]},
        ]

    @pytest.mark.asyncio
    async def test_web_search_call_item_preserved_verbatim(self):
        handler = OpenAIResponsesHandler()
        web_search_item = {
            "id": "ws_123",
            "type": "web_search_call",
            "status": "completed",
            "action": {"type": "search", "query": "codename memo"},
        }
        data = {
            "model": "gpt-5.6",
            "input": [
                web_search_item,
                {"role": "user", "content": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert result["input"][0] is web_search_item
        assert _texts(result["input"][1]) == [COMPRESSED_MARKER]
        assert _texts(result["input"][2]) == ["What is the codename?"]

    @pytest.mark.asyncio
    async def test_row_count_change_falls_back_to_full_conversion(self):
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "input": [
                {"role": "developer", "content": "Always answer in French."},
                {"role": "user", "content": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, DroppingRewriteGuardrail())

        assert len(result["input"]) == 2
        developer = next(item for item in result["input"] if item.get("role") == "developer")
        assert developer["content"] == [{"type": "input_text", "text": "Always answer in French."}]
        assert _texts(next(item for item in result["input"] if item.get("role") == "user")) == [COMPRESSED_MARKER]

    @pytest.mark.asyncio
    async def test_same_inputs_object_back_keeps_the_text_mapping(self):
        handler = OpenAIResponsesHandler()
        original_input = [
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": [{"type": "input_text", "text": "Again"}]},
        ]
        data = {"model": "gpt-5.6", "input": original_input}

        result = await handler.process_input_messages(data, MockGuardrail())

        assert result["input"] is original_input
        assert [_texts(item) for item in result["input"]] == [["Hello [GUARDRAILED]"], ["Again [GUARDRAILED]"]]


class AllToolOutputsRewriteGuardrail(CustomGuardrail):
    """Guardrail that compresses every tool-result row."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        messages = list(inputs.get("structured_messages") or [])
        rewritten = [
            {**m, "content": COMPRESSED_MARKER} if isinstance(m, dict) and m.get("role") == "tool" else m
            for m in messages
        ]
        return {**inputs, "structured_messages": rewritten}


class AssistantRewriteGuardrail(CustomGuardrail):
    """Guardrail that rewrites the first assistant row's content."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        messages = list(inputs.get("structured_messages") or [])
        first = next(i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant")
        rewritten = [{**m, "content": COMPRESSED_MARKER} if i == first else m for i, m in enumerate(messages)]
        return {**inputs, "structured_messages": rewritten}


class RowsCopyingGuardrail(CustomGuardrail):
    """Guardrail that hands back a new list holding the same rows, the way Headroom does when nothing compresses."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "structured_messages": copy.deepcopy(list(inputs.get("structured_messages") or []))}


class RowArgumentsMaskingGuardrail(CustomGuardrail):
    """Guardrail that masks persimmon inside the tool calls of the rows it returns."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        rows: Final = json.dumps(list(inputs.get("structured_messages") or []))
        return {**inputs, "structured_messages": json.loads(rows.replace("persimmon", "[MASKED]"))}


class RowArgumentsAsObjectsGuardrail(CustomGuardrail):
    """Guardrail that hands back the rows with each tool call's arguments parsed to an object, masking persimmon."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        rows: Final = json.loads(json.dumps(list(inputs.get("structured_messages") or [])).replace("persimmon", "[MASKED]"))
        for call in chain.from_iterable(row.get("tool_calls") or [] for row in rows):
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        return {**inputs, "structured_messages": rows}


class FlaggedCallRemovingGuardrail(CustomGuardrail):
    """Guardrail that removes every tool call mentioning persimmon from the rows it returns."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        rows: Final = json.loads(json.dumps(list(inputs.get("structured_messages") or [])))
        kept: Final = [
            {**row, "tool_calls": [call for call in row["tool_calls"] if "persimmon" not in json.dumps(call)]}
            if row.get("tool_calls")
            else row
            for row in rows
        ]
        return {**inputs, "structured_messages": [{k: v for k, v in row.items() if v != []} for row in kept]}


class ToolRowContentGuardrail(CustomGuardrail):
    """Guardrail that sets the content of every tool-result row to the value it was given."""

    def __init__(self, content: object) -> None:
        super().__init__()
        self.content: Final = content

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        rows: Final = [
            {**m, "content": copy.deepcopy(self.content)} if m.get("role") == "tool" else m
            for m in inputs.get("structured_messages") or []
        ]
        return {**inputs, "structured_messages": rows}


class DictStructuredMessagesGuardrail(CustomGuardrail):
    """Guardrail that hands back a raw evaluation dict instead of a message list,
    the way HiddenLayer v2 does."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "structured_messages": {"evaluation": "allowed", "messages": []}}


class NameMaskingStructuredGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        rewritten: Final = [
            {**m, "content": m["content"].replace("Biscuit", "[NAME]")} if isinstance(m.get("content"), str) else m
            for m in inputs.get("structured_messages") or []
        ]
        return {**inputs, "structured_messages": rewritten}


def _parallel_tool_call_input() -> list:
    return [
        {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "read_a", "arguments": "{}"},
        {"id": "fc_2", "type": "function_call", "call_id": "call_2", "name": "read_b", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "memo " * 400},
        {"type": "function_call_output", "call_id": "call_2", "output": "note " * 400},
        {"role": "user", "content": "What is the codename?"},
    ]


SSN = "123-45-6789"
REDACTED_SSN = "<US_SSN>"


def _redacted(value: object) -> object:
    if isinstance(value, str):
        return value.replace(SSN, REDACTED_SSN)
    if isinstance(value, list):
        return [{**part, "text": _redacted(part["text"])} if "text" in part else part for part in value]
    return value


def _per_message_guardrail_server(structured_messages_in_answer: bool) -> Callable[..., MagicMock]:
    """Answers one redacted text per chat row it was shown, the way a guardrail
    that scans per message does, and optionally the rewritten rows themselves."""

    def post(url: str, json: dict, headers: dict, timeout=None) -> MagicMock:
        rows = json["structured_messages"]
        answer: dict = {
            "action": "GUARDRAIL_INTERVENED",
            "texts": [_redacted(row["content"]) if isinstance(row.get("content"), str) else "" for row in rows],
        }
        if structured_messages_in_answer:
            answer["structured_messages"] = [{**row, "content": _redacted(row.get("content"))} for row in rows]
        response = MagicMock()
        response.json.return_value = answer
        response.raise_for_status = MagicMock()
        return response

    return post


def _per_message_redactor() -> GenericGuardrailAPI:
    return GenericGuardrailAPI(
        api_base="https://guardrail.test",
        guardrail_name="per-message-redactor",
        event_hook="pre_call",
        default_on=True,
    )


def _tool_replay_request() -> dict:
    return {
        "model": "gpt-5.6",
        "instructions": "Never repeat the SSN " + SSN + " back.",
        "input": [
            {"role": "user", "content": "Look up " + SSN + " for me."},
            {"type": "function_call", "call_id": "call_1", "name": "lookup_customer", "arguments": '{"id": "42"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": '{"ssn": "' + SSN + '"}'},
        ],
    }


def _string_input_request() -> dict:
    return {
        "model": "gpt-5.6",
        "instructions": "Never repeat the SSN " + SSN + " back.",
        "input": "My SSN is " + SSN + ".",
    }


LOOKUP_ARGUMENTS: Final = '{"id": "42"}'
SSN_LOOKUP_ARGUMENTS: Final = json.dumps({"ssn": SSN})


def _cache_lookup_call(call_id: str, arguments: str) -> None:
    TOOL_CALLS_CACHE.set_cache(
        key=call_id,
        value=ChatCompletionMessageToolCall(
            id=call_id, type="function", function=Function(name="lookup_customer", arguments=arguments)
        ),
    )


def _lookup_turn(call_id: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"type": "function_call", "call_id": call_id, "name": "lookup_customer", "arguments": LOOKUP_ARGUMENTS},
        {"type": "function_call_output", "call_id": call_id, "output": '{"status": "active"}'},
    )


@pytest.fixture(params=[False, True], ids=["cold-worker", "warm-worker"])
def call_id_on_cold_and_warm_worker(request: pytest.FixtureRequest) -> Iterator[str]:
    call_id: Final = f"toolu_{uuid.uuid4().hex}"
    if request.param:
        _cache_lookup_call(call_id, LOOKUP_ARGUMENTS)
    yield call_id
    TOOL_CALLS_CACHE.delete_cache(key=call_id)


@pytest.fixture
def call_id_this_worker_served_with_ssn_arguments() -> Iterator[str]:
    call_id: Final = f"toolu_{uuid.uuid4().hex}"
    _cache_lookup_call(call_id, SSN_LOOKUP_ARGUMENTS)
    yield call_id
    TOOL_CALLS_CACHE.delete_cache(key=call_id)


def _ssn_masked(row: object) -> object:
    serialized: Final = json.dumps(row)
    return json.loads(serialized.replace(SSN, REDACTED_SSN)) if SSN in serialized else row


class SsnMaskingStructuredGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "structured_messages": [_ssn_masked(row) for row in inputs.get("structured_messages") or []]}


def _orphan_tool_output_request(call_id: str) -> dict[str, object]:
    return {
        "model": "anthropic/claude-sonnet-5-5",
        "previous_response_id": "resp_1",
        "input": [
            {"type": "function_call_output", "call_id": call_id, "output": '{"status": "active"}'},
            {"role": "user", "content": "Is the account active?"},
        ],
    }


class TestPerMessageRewriteWriteBack:
    """A guardrail that rewrites per chat row hands the rows back as
    structured_messages, and the handler lands them on the instructions and the
    input items they came from; the same rewrite handed back as texts alone lands
    only where every row has a scanned text (instructions plus a string input) and
    is otherwise rejected by name instead of sent unrewritten."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cache_control", [{"type": "ephemeral", "ttl": "30m"}, {"type": "persistent"}], ids=["ttl-30m", "unknown-type"]
    )
    async def test_an_item_mark_no_chat_row_can_hold_still_lets_the_guardrail_run(self, cache_control: dict):
        guardrail = _per_message_redactor()
        marked_item = {"role": "user", "content": "Look up " + SSN + " for me.", "cache_control": cache_control}
        data = {"model": "gemini/gemini-2.5-flash", "input": [marked_item]}

        with patch.object(guardrail.async_handler, "post", side_effect=_per_message_guardrail_server(True)):
            result = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["input"] == [{**marked_item, "content": "Look up " + REDACTED_SSN + " for me."}]

    @pytest.mark.asyncio
    async def test_structured_rows_land_on_instructions_and_tool_output(self):
        guardrail = _per_message_redactor()
        data = _tool_replay_request()
        function_call_item = data["input"][1]

        with patch.object(guardrail.async_handler, "post", side_effect=_per_message_guardrail_server(True)):
            result = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["instructions"] == "Never repeat the SSN " + REDACTED_SSN + " back."
        assert _texts(result["input"][0]) == ["Look up " + REDACTED_SSN + " for me."]
        assert result["input"][1] == function_call_item
        assert result["input"][2] == {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"ssn": "' + REDACTED_SSN + '"}',
        }

    @pytest.mark.asyncio
    async def test_texts_only_per_message_answer_is_rejected_by_name(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        guardrail = _per_message_redactor()
        data = _tool_replay_request()
        original = copy.deepcopy(data)

        with patch.object(guardrail.async_handler, "post", side_effect=_per_message_guardrail_server(False)):
            with pytest.raises(UnappliableRequestRewrite) as excinfo:
                await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert excinfo.value.guardrail_name == "per-message-redactor"
        assert data["input"] == original["input"]
        assert data["instructions"] == original["instructions"]

    @pytest.mark.asyncio
    async def test_structured_rows_land_on_instructions_and_string_input(self):
        guardrail = _per_message_redactor()
        data = _string_input_request()

        with patch.object(guardrail.async_handler, "post", side_effect=_per_message_guardrail_server(True)):
            result = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["instructions"] == "Never repeat the SSN " + REDACTED_SSN + " back."
        assert [_texts(item) for item in result["input"]] == [["My SSN is " + REDACTED_SSN + "."]]

    @pytest.mark.asyncio
    async def test_texts_only_per_message_answer_over_a_string_input_lands_on_instructions_and_input(self) -> None:
        guardrail = _per_message_redactor()
        data = _string_input_request()

        with patch.object(guardrail.async_handler, "post", side_effect=_per_message_guardrail_server(False)):
            result = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["instructions"] == "Never repeat the SSN " + REDACTED_SSN + " back."
        assert result["input"] == "My SSN is " + REDACTED_SSN + "."


class TestProvenancePatching:
    """The O(n) provenance pass must keep patching rewritten rows in place for the
    shapes real agent loops produce, and fall back safely everywhere else."""

    @pytest.mark.asyncio
    async def test_parallel_tool_call_outputs_both_patched(self):
        handler = OpenAIResponsesHandler()
        raw_input = _parallel_tool_call_input()
        fc_1, fc_2 = raw_input[0], raw_input[1]
        data = {"model": "gpt-5.6", "input": raw_input}

        result = await handler.process_input_messages(data, AllToolOutputsRewriteGuardrail())

        assert result["input"][0] is fc_1
        assert result["input"][1] is fc_2
        assert result["input"][2] == {"type": "function_call_output", "call_id": "call_1", "output": COMPRESSED_MARKER}
        assert result["input"][3] == {"type": "function_call_output", "call_id": "call_2", "output": COMPRESSED_MARKER}
        assert result["input"][4] == {"role": "user", "content": "What is the codename?"}

    @pytest.mark.asyncio
    async def test_assistant_turn_with_tool_call_keeps_items_verbatim(self):
        handler = OpenAIResponsesHandler()
        assistant_item = {"role": "assistant", "content": "Let me read the memo."}
        function_call_item = {
            "id": "fc_9",
            "type": "function_call",
            "call_id": "call_9",
            "name": "read_document",
            "arguments": '{"path": "memo.txt"}',
        }
        data = {
            "model": "gpt-5.6",
            "input": [
                assistant_item,
                function_call_item,
                {"type": "function_call_output", "call_id": "call_9", "output": "memo " * 400},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, ToolOutputRewriteGuardrail())

        assert result["input"][0] is assistant_item
        assert result["input"][1] is function_call_item
        assert result["input"][2] == {"type": "function_call_output", "call_id": "call_9", "output": COMPRESSED_MARKER}

    @pytest.mark.asyncio
    async def test_rewrite_of_merged_tool_call_message_falls_back(self):
        handler = OpenAIResponsesHandler()
        raw_input = _parallel_tool_call_input()
        data = {"model": "gpt-5.6", "input": raw_input}

        result = await handler.process_input_messages(data, AssistantRewriteGuardrail())

        assert not any(item is original for item in result["input"] for original in raw_input)
        assistant_items = [item for item in result["input"] if item.get("role") == "assistant"]
        assert [_texts(item) for item in assistant_items] == [[COMPRESSED_MARKER]]

    @pytest.mark.asyncio
    async def test_rewrite_of_lone_function_call_message_falls_back(self):
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "input": [
                {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "read_a", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "memo memo"},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        raw_input = data["input"]
        result = await handler.process_input_messages(data, AssistantRewriteGuardrail())

        assert not any(item is original for item in result["input"] for original in raw_input)
        assistant_items = [item for item in result["input"] if item.get("role") == "assistant"]
        assert [_texts(item) for item in assistant_items] == [[COMPRESSED_MARKER]]

    @pytest.mark.asyncio
    async def test_masked_compaction_summary_stays_a_compaction_item_that_drops_older_history(self) -> None:
        data: Final = {
            "model": "claude-sonnet-5-5",
            "input": [
                {"role": "user", "content": "My cat is Biscuit. " * 200},
                {"role": "assistant", "content": "Noted."},
                {
                    "type": "compaction",
                    "id": "cmp_1",
                    "encrypted_content": json.dumps({"type": "compaction", "content": "Cat is Biscuit."}),
                },
                {"role": "user", "content": "Cat name?"},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, NameMaskingStructuredGuardrail())

        assert compaction_summary(result["input"][2]) == "Cat is [NAME]."
        provider_messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=result["input"], responses_api_request={}, only_since_compaction=True
        )
        assert [message["content"] for message in provider_messages] == ["Cat is [NAME].", "Cat name?"]

    @pytest.mark.asyncio
    async def test_rewrite_patches_in_place_whether_or_not_this_worker_served_the_tool_call(
        self, call_id_on_cold_and_warm_worker: str
    ) -> None:
        call_id: Final = call_id_on_cold_and_warm_worker
        later_items: Final = [
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "I need the customer record first."}],
                "encrypted_content": "signed-thinking-blob",
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": call_id,
                "name": "lookup_customer",
                "arguments": LOOKUP_ARGUMENTS,
            },
            {"type": "function_call_output", "call_id": call_id, "output": '{"status": "active"}'},
            {"role": "user", "content": "Is the account active?"},
        ]
        data: Final = {
            "model": "anthropic/claude-sonnet-5-5",
            "input": [{"role": "user", "content": "Look up " + SSN + " for me."}, *copy.deepcopy(later_items)],
        }
        guardrail: Final = _per_message_redactor()

        with patch.object(guardrail.async_handler, "post", side_effect=_per_message_guardrail_server(True)):
            result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["input"] == [{"role": "user", "content": "Look up " + REDACTED_SSN + " for me."}, *later_items]

    @pytest.mark.asyncio
    async def test_guardrail_masks_the_arguments_of_the_tool_call_this_worker_cached(
        self, call_id_this_worker_served_with_ssn_arguments: str
    ) -> None:
        call_id: Final = call_id_this_worker_served_with_ssn_arguments
        data: Final = _orphan_tool_output_request(call_id)

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, SsnMaskingStructuredGuardrail())

        assert SSN not in json.dumps(result["input"])
        assert [(item["call_id"], item["arguments"]) for item in result["input"] if item["type"] == "function_call"] == [
            (call_id, json.dumps({"ssn": REDACTED_SSN}))
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_turn",
        [
            pytest.param(
                lambda call_id: [{"type": "function_call_output", "call_id": call_id, "output": "active"}],
                id="orphan-output",
            ),
            pytest.param(
                lambda call_id: [
                    {"id": call_id, "type": "function_call", "name": "lookup_customer", "arguments": LOOKUP_ARGUMENTS},
                    {"type": "function_call_output", "call_id": call_id, "output": "active"},
                ],
                id="function-call-keyed-by-id",
            ),
            pytest.param(
                lambda call_id: [
                    {"type": "custom_tool_call", "call_id": call_id, "name": "apply_patch", "input": "*** Begin Patch"},
                    {"type": "custom_tool_call_output", "call_id": call_id, "output": "Done"},
                ],
                id="custom-tool-call",
            ),
            pytest.param(
                lambda call_id: [
                    {"type": "function_call_output", "call_id": call_id, "output": "pending"},
                    {"type": "function_call_output", "call_id": call_id, "output": "active"},
                ],
                id="repeated-output",
            ),
            pytest.param(
                lambda call_id: [
                    {
                        "id": "cu_1",
                        "type": "computer_call",
                        "call_id": call_id,
                        "action": {"type": "screenshot"},
                        "pending_safety_checks": [],
                        "status": "completed",
                    },
                    {
                        "type": "computer_call_output",
                        "call_id": call_id,
                        "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,AAAA"},
                    },
                ],
                id="computer-call",
            ),
        ],
    )
    async def test_rewrite_after_a_tool_turn_patches_in_place_whether_or_not_this_worker_served_its_call(
        self,
        call_id_on_cold_and_warm_worker: str,
        tool_turn: Callable[[str], list[dict[str, object]]],
    ) -> None:
        call_id: Final = call_id_on_cold_and_warm_worker
        tool_items: Final = tool_turn(call_id)
        data: Final = {
            "model": "anthropic/claude-sonnet-5-5",
            "input": [*copy.deepcopy(tool_items), {"role": "user", "content": "Is " + SSN + " active?"}],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, SsnMaskingStructuredGuardrail())

        assert result["input"] == [*tool_items, {"role": "user", "content": "Is " + REDACTED_SSN + " active?"}]

    @pytest.mark.asyncio
    async def test_rewrite_of_a_long_tool_history_patches_in_place_with_bounded_memory(self) -> None:
        tool_items: Final = tuple(chain.from_iterable(_lookup_turn(f"toolu_{index}") for index in range(2000)))
        data: Final = {
            "model": "anthropic/claude-sonnet-5-5",
            "input": [*copy.deepcopy(tool_items), {"role": "user", "content": "Is " + SSN + " active?"}],
        }

        tracemalloc.start()
        try:
            result: Final = await OpenAIResponsesHandler().process_input_messages(data, SsnMaskingStructuredGuardrail())
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert result["input"] == [*tool_items, {"role": "user", "content": "Is " + REDACTED_SSN + " active?"}]
        assert peak_bytes < 60_000_000

    def test_provenance_bails_on_non_mapping_item(self):
        from litellm.llms.openai.responses.guardrail_translation.handler import _input_item_provenance

        assert _input_item_provenance(["not a mapping"], []) is None

    def test_provenance_reads_a_self_named_namespace_echo_with_the_request_tools(self):
        from litellm.llms.openai.responses.guardrail_translation.handler import _input_item_provenance
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
        )

        tools = [{"type": "namespace", "name": "search", "tools": [{"type": "function", "name": "search"}]}]
        raw_input = [
            {"role": "user", "content": "Search for the release notes."},
            {"type": "function_call", "name": "search", "namespace": "search", "call_id": "call_1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "found"},
        ]
        expected = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=raw_input, responses_api_request={"tools": tools}
        )

        assert expected[1]["tool_calls"][0]["function"]["name"] == "search__search"
        assert _input_item_provenance(raw_input, expected, tools) is not None
        assert _input_item_provenance(raw_input, expected) is None

    def test_provenance_bails_when_expected_messages_disagree(self):
        from litellm.llms.openai.responses.guardrail_translation.handler import _input_item_provenance

        assert _input_item_provenance([{"role": "user", "content": "hi"}], [{"role": "user", "content": "bye"}]) is None

    def test_provenance_bails_on_unpredicted_merge(self):
        from litellm.llms.openai.responses.guardrail_translation.handler import _input_item_provenance
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
        )

        raw_input = [
            {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "read_a", "arguments": "{}"},
            {"role": "assistant", "content": "Reading the memo now."},
        ]
        expected = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=raw_input, responses_api_request={}
        )
        assert len(expected) == 1
        assert _input_item_provenance(raw_input, expected) is None

    def test_provenance_maps_and_taints_parallel_tool_calls(self):
        from litellm.llms.openai.responses.guardrail_translation.handler import _input_item_provenance
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
        )

        raw_input = _parallel_tool_call_input()
        expected = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=raw_input, responses_api_request={}
        )
        provenance = _input_item_provenance(raw_input, expected)
        assert provenance is not None
        item_for_message, tainted = provenance
        assert tainted == {0}
        assert dict(item_for_message) == {1: 2, 2: 3, 3: 4}


class TestDictStructuredMessagesGuard:
    """A guardrail handing back a non-list structured_messages payload must not
    blow up the request; the write-back is skipped instead."""

    @pytest.mark.asyncio
    async def test_list_input_survives_dict_structured_messages(self):
        handler = OpenAIResponsesHandler()
        original_input = [{"role": "user", "content": "Hello"}]
        data = {"model": "gpt-5.6", "input": original_input}

        result = await handler.process_input_messages(data, DictStructuredMessagesGuardrail())

        assert result["input"] is original_input
        assert result["input"] == [{"role": "user", "content": "Hello"}]

    @pytest.mark.asyncio
    async def test_string_input_survives_dict_structured_messages(self):
        handler = OpenAIResponsesHandler()
        data = {"model": "gpt-5.6", "input": "Hello there"}

        result = await handler.process_input_messages(data, DictStructuredMessagesGuardrail())

        assert result["input"] == "Hello there"


class SystemRewriteGuardrail(CustomGuardrail):
    """Guardrail that rewrites the system row, the way prompt-hardening guardrails do."""

    def __init__(self, rewritten_content: Any = COMPRESSED_MARKER):
        super().__init__()
        self.rewritten_content = rewritten_content

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        messages = list(inputs.get("structured_messages") or [])
        first = next(i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "system")
        rewritten = [{**m, "content": self.rewritten_content} if i == first else m for i, m in enumerate(messages)]
        return {**inputs, "structured_messages": rewritten}


class TestPatchEdgeBranches:
    @pytest.mark.asyncio
    async def test_multimodal_user_item_rewritten_through_conversion(self):
        handler = OpenAIResponsesHandler()
        data = {
            "model": "gpt-5.6",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "memo " * 400}]},
                {"role": "user", "content": "What is the codename?"},
            ],
        }

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert _texts(result["input"][0]) == [COMPRESSED_MARKER]
        assert result["input"][1] == {"role": "user", "content": "What is the codename?"}

    @pytest.mark.asyncio
    async def test_instructions_rewrite_lands_in_instructions_field(self):
        handler = OpenAIResponsesHandler()
        user_item = {"role": "user", "content": "What is the codename?"}
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [user_item],
        }

        result = await handler.process_input_messages(data, SystemRewriteGuardrail())

        assert result["instructions"] == COMPRESSED_MARKER
        assert result["input"][0] is user_item

    @pytest.mark.asyncio
    async def test_non_string_instructions_rewrite_falls_back(self):
        handler = OpenAIResponsesHandler()
        user_item = {"role": "user", "content": "What is the codename?"}
        data = {
            "model": "gpt-5.6",
            "instructions": "Answer from the memo only.",
            "input": [user_item],
        }

        result = await handler.process_input_messages(
            data, SystemRewriteGuardrail(rewritten_content=[{"type": "text", "text": COMPRESSED_MARKER}])
        )

        assert result["input"][0] is not user_item

    @pytest.mark.asyncio
    async def test_unpredicted_merge_falls_back_through_patch(self):
        handler = OpenAIResponsesHandler()
        raw_input = [
            {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "read_a", "arguments": "{}"},
            {"role": "assistant", "content": "Reading the memo now."},
            {"type": "function_call_output", "call_id": "call_1", "output": "memo memo"},
            {"role": "user", "content": "memo " * 400},
        ]
        data = {"model": "gpt-5.6", "input": raw_input}

        result = await handler.process_input_messages(data, StructuredRewriteGuardrail())

        assert not any(item is original for item in result["input"] for original in raw_input)
        user_items = [item for item in result["input"] if item.get("role") == "user"]
        assert _texts(user_items[0]) == [COMPRESSED_MARKER]

    def test_item_rewrite_field_ignores_non_string_type(self):
        from litellm.llms.openai.responses.guardrail_translation.handler import _item_rewrite_field

        assert _item_rewrite_field({"type": 123, "content": "hello"}) is None


class ToolEditingGuardrail(CustomGuardrail):
    """Guardrail that rewrites the flattened chat tools it was handed through ``edit``"""

    def __init__(self, edit: Callable[[list[dict]], list[dict]], **kwargs):
        super().__init__(**kwargs)
        self.edit = edit

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Any | None = None,
    ) -> GenericGuardrailAPIInputs:
        inputs["tools"] = self.edit(list(inputs.get("tools") or []))
        return inputs


def _codex_request(input_value):
    """A Responses API request shaped like what the Codex CLI sends when an MCP server is configured"""
    return {
        "model": "gpt-5.3-codex",
        "input": input_value,
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                "strict": False,
            },
            {
                "type": "namespace",
                "name": "mcp__confluence",
                "description": "Confluence tools",
                "tools": [
                    {
                        "type": "function",
                        "name": "confluence_get_page",
                        "description": "Get a page",
                        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                        "strict": False,
                    },
                    {
                        "type": "function",
                        "name": "confluence_search",
                        "description": "Search pages",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                        "strict": False,
                    },
                ],
            },
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "Apply a patch",
                "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "x"'},
            },
            {"type": "web_search"},
        ],
    }


def _tool_named(tools, name):
    return next(tool for tool in tools if tool.get("name") == name)


def _with_description(chat_tool: dict, description: str) -> dict:
    return {**chat_tool, "function": {**chat_tool["function"], "description": description}}


def _replayed_tool_calls(messages: list[dict]) -> list[dict]:
    return list(chain.from_iterable(message.get("tool_calls") or [] for message in messages))


_LONG_NAMESPACE: Final = "mcp__codex_apps__codex_document_control"
_LONG_MEMBER: Final = "_get_document_tool_schemas"
_LONG_MEMBER_TOOLS: Final = (
    {
        "type": "namespace",
        "name": _LONG_NAMESPACE,
        "description": "Document tools",
        "tools": [{"type": "function", "name": _LONG_MEMBER, "description": "Get schemas", "parameters": {}}],
    },
)


def _replayed_long_member_call_input(call: dict) -> list[dict]:
    return [
        {"type": "message", "role": "user", "content": "Get the schemas"},
        call,
        {"type": "function_call_output", "call_id": call["call_id"], "output": "the schemas"},
        {"type": "message", "role": "user", "content": "Thanks"},
    ]


def _function_tool_descriptions(tools: list[dict]) -> list[tuple[str | None, str, str]]:
    return [
        (tool["name"] if tool["type"] == "namespace" else None, function["name"], function["description"])
        for tool in tools
        for function in (tool["tools"] if tool["type"] == "namespace" else [tool])
    ]


class TestOpenAIResponsesHandlerNamespaceTools:
    """Codex sends MCP tools as ``namespace`` tools; a guardrail must never flatten them (GH #39183)"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "input_value",
        ["hi", [{"role": "user", "content": "hi", "type": "message"}]],
        ids=["string_input", "list_input"],
    )
    async def test_pass_through_guardrail_leaves_tools_untouched(self, input_value):
        data = _codex_request(input_value)
        expected_tools = copy.deepcopy(data["tools"])

        result = await OpenAIResponsesHandler().process_input_messages(
            data, MockPassThroughGuardrail(guardrail_name="test")
        )

        assert result["tools"] == expected_tools

    @pytest.mark.asyncio
    async def test_scanning_tools_with_malformed_flags_leaves_them_for_the_route_to_judge(self):
        data: Final = _codex_request("hi")
        data["tools"][0]["defer_loading"] = "false"
        data["tools"][1]["tools"][0]["allowed_callers"] = "direct"
        data["tools"][2]["defer_loading"] = 1
        data["tools"].append({"type": "tool_search", "execution": ""})
        expected_tools: Final = copy.deepcopy(data["tools"])
        guardrail: Final = MockRecordingGuardrail(guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["tools"] == expected_tools
        assert [tool["function"]["name"] for tool in guardrail.seen_inputs[0]["tools"]] == [
            "get_weather",
            "mcp__confluence__confluence_get_page",
            "mcp__confluence__confluence_search",
            "apply_patch",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("top_level", [False, True], ids=["sibling_member", "top_level_function"])
    async def test_scanning_tools_whose_chat_names_collide_leaves_them_for_the_route_to_judge(self, top_level: bool):
        namespace: Final = "mcp__codex_apps__codex_document_control"
        long_member: Final = {
            "type": "function",
            "name": "_get_document_tool_schemas",
            "parameters": {"type": "object"},
        }
        shortened: Final = chat_member_name(namespace, long_member["name"])
        colliding: Final = {
            "type": "function",
            "name": shortened if top_level else shortened.removeprefix(f"{namespace}__"),
            "parameters": {"type": "object"},
        }
        members: Final = [long_member] if top_level else [long_member, colliding]
        data: Final = {
            **_codex_request("hi"),
            "tools": [*([colliding] if top_level else []), {"type": "namespace", "name": namespace, "tools": members}],
        }
        expected_tools: Final = copy.deepcopy(data["tools"])
        guardrail: Final = MockRecordingGuardrail(guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["tools"] == expected_tools
        assert [tool["function"]["name"] for tool in guardrail.seen_inputs[0]["tools"]] == (
            [shortened, f"{namespace}__{long_member['name']}"]
            if top_level
            else [f"{namespace}__{long_member['name']}", shortened]
        )

    @staticmethod
    def _tools_sharing_a_shortened_name(top_level: bool) -> tuple[list[dict], dict, dict, str]:
        namespace: Final = "mcp__codex_apps__codex_document_control"
        long_member: Final = {
            "type": "function",
            "name": "_get_document_tool_schemas",
            "description": "Fetch the schemas of a document",
            "parameters": {"type": "object"},
        }
        shortened: Final = chat_member_name(namespace, long_member["name"])
        colliding: Final = {
            "type": "function",
            "name": shortened if top_level else shortened.removeprefix(f"{namespace}__"),
            "description": "Fetch the raw bytes of a document",
            "parameters": {"type": "object"},
        }
        tools: Final = (
            [colliding, {"type": "namespace", "name": namespace, "tools": [long_member]}]
            if top_level
            else [{"type": "namespace", "name": namespace, "tools": [long_member, colliding]}]
        )
        return tools, long_member, colliding, namespace

    @pytest.mark.asyncio
    @pytest.mark.parametrize("top_level", [False, True], ids=["sibling_member", "top_level_function"])
    async def test_a_guardrail_dropping_the_first_of_two_tools_sharing_a_shortened_name_keeps_the_second(
        self, top_level: bool
    ):
        tools, long_member, colliding, namespace = self._tools_sharing_a_shortened_name(top_level)
        expected_tools: Final = (
            [{"type": "namespace", "name": namespace, "tools": [long_member]}]
            if top_level
            else [{"type": "namespace", "name": namespace, "tools": [colliding]}]
        )
        guardrail: Final = ToolEditingGuardrail(edit=lambda chat_tools: chat_tools[1:], guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request("hi"), "tools": tools}, guardrail
        )

        assert result["tools"] == expected_tools

    @pytest.mark.asyncio
    @pytest.mark.parametrize("top_level", [False, True], ids=["sibling_member", "top_level_function"])
    async def test_a_guardrail_dropping_one_tool_sharing_a_shortened_name_edits_the_one_it_kept(self, top_level: bool):
        tools, long_member, colliding, namespace = self._tools_sharing_a_shortened_name(top_level)
        expected_tools: Final = (
            [{"type": "namespace", "name": namespace, "tools": [{**long_member, "description": "edited"}]}]
            if top_level
            else [{"type": "namespace", "name": namespace, "tools": [{**colliding, "description": "edited"}]}]
        )
        guardrail: Final = ToolEditingGuardrail(
            edit=lambda chat_tools: [_with_description(chat_tools[1], "edited")], guardrail_name="test"
        )

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request("hi"), "tools": tools}, guardrail
        )

        assert result["tools"] == expected_tools

    @staticmethod
    def _top_level_function_named_like_a_member(member_parameters: dict) -> list[dict]:
        return [
            {
                "type": "function",
                "name": "mcp__docs__get_document",
                "description": "Top-level document getter",
                "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}},
            },
            {
                "type": "namespace",
                "name": "mcp__docs",
                "tools": [
                    {
                        "type": "function",
                        "name": "get_document",
                        "description": "Namespace document getter",
                        "parameters": member_parameters,
                    }
                ],
            },
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "dropped, expected",
        [
            (0, [("mcp__docs", "get_document", "edited")]),
            (1, [(None, "mcp__docs__get_document", "edited")]),
        ],
        ids=["drop_top_level", "drop_member"],
    )
    async def test_a_guardrail_dropping_one_of_two_same_named_tools_edits_the_one_it_kept(
        self, dropped: int, expected: list[tuple[str | None, str, str]]
    ):
        tools: Final = self._top_level_function_named_like_a_member(
            {"type": "object", "properties": {"path": {"type": "string"}}}
        )
        guardrail: Final = ToolEditingGuardrail(
            edit=lambda chat_tools: [_with_description(chat_tools[1 - dropped], "edited")], guardrail_name="test"
        )

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request("hi"), "tools": tools}, guardrail
        )

        assert _function_tool_descriptions(result["tools"]) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "dropped, expected",
        [
            (0, [("mcp__docs", "get_document", "Namespace document getter")]),
            (1, [(None, "mcp__docs__get_document", "Top-level document getter")]),
        ],
        ids=["drop_top_level", "drop_member"],
    )
    async def test_a_guardrail_dropping_one_of_two_same_named_tools_and_stripping_defaults_keeps_the_right_one(
        self, dropped: int, expected: list[tuple[str | None, str, str]]
    ):
        tools: Final = self._top_level_function_named_like_a_member(
            {"type": "object", "properties": {"doc_id": {"type": "string"}}}
        )

        def drop_and_strip_defaults(chat_tools: list[dict]) -> list[dict]:
            kept: Final = chat_tools[1 - dropped]
            function: Final = {key: value for key, value in kept["function"].items() if key != "strict"}
            return [{**kept, "function": function}]

        guardrail: Final = ToolEditingGuardrail(edit=drop_and_strip_defaults, guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request("hi"), "tools": tools}, guardrail
        )

        assert _function_tool_descriptions(result["tools"]) == expected

    @pytest.mark.asyncio
    async def test_a_guardrail_dropping_one_of_two_same_named_tools_and_rewriting_the_other_beyond_recognition_is_rejected(
        self,
    ):
        tools: Final = self._top_level_function_named_like_a_member(
            {"type": "object", "properties": {"doc_id": {"type": "string"}}}
        )
        guardrail: Final = ToolEditingGuardrail(
            edit=lambda chat_tools: [_with_description(chat_tools[1], "edited")], guardrail_name="test"
        )

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIResponsesHandler().process_input_messages({**_codex_request("hi"), "tools": tools}, guardrail)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dropped", [0, 1], ids=["drop_first", "drop_second"])
    async def test_a_guardrail_dropping_one_of_two_same_named_top_level_functions_edits_the_one_it_kept(
        self, dropped: int
    ):
        parameters: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
        tools: Final = [
            {"type": "function", "name": "lookup_city", "description": "Look up a city", "parameters": parameters},
            {"type": "function", "name": "lookup_city", "description": "Find a city", "parameters": parameters},
        ]
        guardrail: Final = ToolEditingGuardrail(
            edit=lambda chat_tools: [_with_description(chat_tools[1 - dropped], "edited")], guardrail_name="test"
        )

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request("hi"), "tools": tools}, guardrail
        )

        assert _function_tool_descriptions(result["tools"]) == [(None, "lookup_city", "edited")]

    @pytest.mark.asyncio
    async def test_a_guardrail_sees_a_replayed_long_member_call_under_the_name_it_sees_the_tool_by(self):
        call: Final = {
            "type": "function_call",
            "namespace": _LONG_NAMESPACE,
            "name": _LONG_MEMBER,
            "call_id": "call_1",
            "arguments": "{}",
        }
        guardrail: Final = MockRecordingGuardrail(guardrail_name="test")

        await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request(_replayed_long_member_call_input(call)), "tools": list(_LONG_MEMBER_TOOLS)}, guardrail
        )

        seen: Final = guardrail.seen_inputs[0]
        tool_names: Final = [tool["function"]["name"] for tool in seen["tools"]]
        call_names: Final = [call["function"]["name"] for call in _replayed_tool_calls(seen["structured_messages"])]
        assert call_names == tool_names == [f"{_LONG_NAMESPACE}__{_LONG_MEMBER}"]

    @pytest.mark.asyncio
    async def test_a_message_rewrite_resends_a_replayed_long_member_call_as_it_came(self):
        call: Final = {
            "type": "function_call",
            "namespace": _LONG_NAMESPACE,
            "name": _LONG_MEMBER,
            "call_id": "call_1",
            "arguments": "{}",
            "id": "fc_1",
            "status": "completed",
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            {**_codex_request(_replayed_long_member_call_input(call)), "tools": list(_LONG_MEMBER_TOOLS)},
            StructuredRewriteGuardrail(guardrail_name="test"),
        )

        assert result["input"][0]["content"] == COMPRESSED_MARKER
        assert [item for item in result["input"] if item.get("type") == "function_call"] == [call]

    @pytest.mark.asyncio
    async def test_a_function_only_guardrail_keeps_the_tool_search_tool_it_never_scans(self):
        data: Final = _codex_request("hi")
        data["tools"] = [{"type": "tool_search"}, {**data["tools"][0], "defer_loading": True}]
        expected_tools: Final = copy.deepcopy(data["tools"])
        scanned: Final[list[list[dict]]] = []

        def keep_functions(tools):
            scanned.append(copy.deepcopy(tools))
            return [tool for tool in tools if tool["type"] == "function"]

        result: Final = await OpenAIResponsesHandler().process_input_messages(
            data, ToolEditingGuardrail(edit=keep_functions, guardrail_name="test")
        )

        assert result["tools"] == expected_tools
        assert [tool["type"] for tool in scanned[0]] == ["function"]

    @pytest.mark.asyncio
    async def test_appending_guardrail_keeps_namespace_and_adds_tool(self):
        data = _codex_request("hi")
        expected_tools = copy.deepcopy(data["tools"])

        result = await OpenAIResponsesHandler().process_input_messages(
            data, ToolAppendingGuardrail(guardrail_name="test")
        )

        assert result["tools"][:-1] == expected_tools
        assert result["tools"][-1]["type"] == "function"
        assert result["tools"][-1]["name"] == "injected_tool"

    @pytest.mark.asyncio
    async def test_dropping_one_member_prunes_only_that_member(self):
        data = _codex_request("hi")
        expected_tools = copy.deepcopy(data["tools"])
        guardrail = ToolEditingGuardrail(
            edit=lambda tools: [t for t in tools if t["function"]["name"] != "mcp__confluence__confluence_search"],
            guardrail_name="test",
        )

        result = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        namespace = _tool_named(result["tools"], "mcp__confluence")
        assert [member["name"] for member in namespace["tools"]] == ["confluence_get_page"]
        assert namespace["tools"][0] == expected_tools[1]["tools"][0]
        assert [t for t in result["tools"] if t is not namespace] == [expected_tools[0], *expected_tools[2:]]

    @pytest.mark.asyncio
    async def test_editing_a_member_lands_on_that_member_without_the_namespace_prefix(self):
        data = _codex_request("hi")
        expected_tools = copy.deepcopy(data["tools"])

        def redact_search(tools):
            for tool in tools:
                if tool["function"]["name"] == "mcp__confluence__confluence_search":
                    tool["function"]["description"] = "Confluence tools\n\nREDACTED"
            return tools

        result = await OpenAIResponsesHandler().process_input_messages(
            data, ToolEditingGuardrail(edit=redact_search, guardrail_name="test")
        )

        namespace = _tool_named(result["tools"], "mcp__confluence")
        assert namespace["tools"][0] == expected_tools[1]["tools"][0]
        assert namespace["tools"][1] == {**expected_tools[1]["tools"][1], "description": "REDACTED"}
        assert {k: v for k, v in namespace.items() if k != "tools"} == {
            k: v for k, v in expected_tools[1].items() if k != "tools"
        }

    @pytest.mark.asyncio
    async def test_dropping_every_member_drops_the_namespace(self):
        data = _codex_request("hi")
        expected_tools = copy.deepcopy(data["tools"])
        guardrail = ToolEditingGuardrail(
            edit=lambda tools: [t for t in tools if not t["function"]["name"].startswith("mcp__confluence__")],
            guardrail_name="test",
        )

        result = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert result["tools"] == [expected_tools[0], *expected_tools[2:]]

    @pytest.mark.asyncio
    async def test_edited_top_level_function_is_rewritten_in_place(self):
        data = _codex_request("hi")
        expected_tools = copy.deepcopy(data["tools"])

        def rename_weather(tools):
            for tool in tools:
                if tool["function"]["name"] == "get_weather":
                    tool["function"]["description"] = "Weather lookup (guarded)"
            return tools

        result = await OpenAIResponsesHandler().process_input_messages(
            data, ToolEditingGuardrail(edit=rename_weather, guardrail_name="test")
        )

        assert result["tools"][0] == {**expected_tools[0], "description": "Weather lookup (guarded)"}
        assert result["tools"][1:] == expected_tools[1:]


class TestOpenAIResponsesHandlerMalformedTools:
    @pytest.mark.asyncio
    async def test_request_tools_that_are_not_a_list_never_reach_the_guardrail(self):
        handler = OpenAIResponsesHandler()
        seen: list[list[dict]] = []

        def record(tools):
            seen.append(tools)
            return tools

        guardrail = ToolEditingGuardrail(edit=record, guardrail_name="test")
        data = {"input": "hi", "tools": {"type": "function", "name": "get_weather"}}

        result = await handler.process_input_messages(data, guardrail)

        assert seen == [[]]
        assert result["input"] == "hi"


class TestBuildBlockSseChunks:
    """build_block_sse_chunks turns a streaming ModifyResponseException into 200 SSE events"""

    def _exc(self, original_response=None):
        from litellm.exceptions import ModifyResponseException

        return ModifyResponseException(
            message="Blocked by policy.",
            model="gpt-5.4-mini",
            request_data={},
            guardrail_name="test",
            original_response=original_response,
        )

    def _payloads(self, chunks):
        import json

        payloads: Final = [
            json.loads(next(line[6:] for line in chunk.decode().splitlines() if line.startswith("data: ")))
            for chunk in chunks
        ]
        assert [chunk.decode().splitlines()[0] for chunk in chunks] == [
            f"event: {payload['type']}" for payload in payloads
        ]
        return payloads

    def test_standalone_block_emits_complete_synthetic_stream(self):
        handler = OpenAIResponsesHandler()
        payloads = self._payloads(handler.build_block_sse_chunks(self._exc(), stream_started=False))
        types = [payload["type"] for payload in payloads]
        assert types[0] == "response.created"
        assert types[-1] == "response.completed"
        completed = payloads[-1]["response"]
        assert completed["id"].startswith("resp_")
        assert completed["model"] == "gpt-5.4-mini"
        assert completed["output"][0]["content"][0]["text"] == "Blocked by policy."

    @pytest.mark.parametrize("stream_started", [False, True])
    def test_block_message_reaches_an_sdk_reader_once(self, stream_started):
        import httpx
        import openai

        created_event = {
            "type": "response.created",
            "response": {
                "id": "resp_live",
                "object": "response",
                "created_at": 1,
                "model": "gpt-5.4-mini",
                "status": "in_progress",
                "output": [],
            },
        }
        yielded = [created_event] if stream_started else []
        already_sent = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in yielded)
        block_chunks = OpenAIResponsesHandler().build_block_sse_chunks(
            self._exc(original_response=yielded), stream_started=stream_started, responses_so_far=yielded
        )
        sse_body = already_sent + b"".join(block_chunks)
        client = openai.OpenAI(
            api_key="sk-test",
            base_url="http://guardrail.test/v1",
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)
                )
            ),
        )

        with client.responses.stream(model="gpt-5.4-mini", input="hi") as stream:
            text_snapshots = [event.snapshot for event in stream if event.type == "response.output_text.delta"]

        assert text_snapshots[-1] == "Blocked by policy."

    def test_continuation_appends_item_at_next_output_index_with_real_usage(self):
        handler = OpenAIResponsesHandler()
        yielded = [
            {"type": "response.created", "response": {"id": "resp_live", "model": "gpt-5.4-mini-2026-01-01"}},
            {"type": "response.output_item.added", "output_index": 2, "item": {"id": "msg_orig"}},
        ]
        original = yielded + [
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_live",
                    "model": "gpt-5.4-mini-2026-01-01",
                    "output": [],
                    "usage": {"input_tokens": 7, "output_tokens": 21, "total_tokens": 28},
                },
            }
        ]
        payloads = self._payloads(
            handler.build_block_sse_chunks(
                self._exc(original_response=original), stream_started=True, responses_so_far=yielded
            )
        )
        types = [payload["type"] for payload in payloads]
        assert "response.created" not in types
        assert types[0] == "response.output_item.done"
        assert payloads[0]["output_index"] == 2
        assert payloads[0]["item"]["id"] == "msg_orig"
        assert payloads[0]["item"]["status"] == "completed"
        assert types[1] == "response.output_item.added"
        assert payloads[1]["output_index"] == 3
        completed = payloads[-1]["response"]
        assert completed["id"] == "resp_live"
        assert completed["model"] == "gpt-5.4-mini-2026-01-01"
        assert completed["output"][0]["content"][0]["text"] == "Blocked by policy."
        assert completed["usage"] == {"input_tokens": 7, "output_tokens": 21, "total_tokens": 28}

    def test_continuation_numbers_every_event_after_the_last_one_relayed(self):
        yielded: Final = [
            {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_live", "output": []}},
            {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {"id": "msg_orig", "type": "message", "role": "assistant"},
            },
            {
                "type": "response.output_text.delta",
                "sequence_number": 2,
                "item_id": "msg_orig",
                "output_index": 0,
                "content_index": 0,
                "delta": "partial",
            },
        ]

        payloads: Final = self._payloads(
            OpenAIResponsesHandler().build_block_sse_chunks(
                self._exc(original_response=yielded), stream_started=True, responses_so_far=yielded
            )
        )

        assert payloads[-1]["type"] == "response.completed"
        assert [payload.get("sequence_number") for payload in payloads] == list(range(3, 3 + len(payloads)))

    def test_continuation_reads_usage_from_typed_completed_event(self):
        from litellm.types.llms.openai import (
            ResponseCompletedEvent,
            ResponsesAPIResponse,
            ResponsesAPIStreamEvents,
        )

        handler = OpenAIResponsesHandler()
        original = [
            ResponseCompletedEvent(
                type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=ResponsesAPIResponse.model_validate(
                    {
                        "id": "resp_live",
                        "created_at": 1,
                        "model": "gpt-5.4-mini",
                        "output": [],
                        "usage": {"input_tokens": 7, "output_tokens": 21, "total_tokens": 28},
                    }
                ),
            )
        ]
        payloads = self._payloads(
            handler.build_block_sse_chunks(
                self._exc(original_response=original), stream_started=True, responses_so_far=[]
            )
        )
        completed = payloads[-1]["response"]
        assert completed["usage"]["input_tokens"] == 7
        assert completed["usage"]["output_tokens"] == 21
        assert completed["usage"]["total_tokens"] == 28

    def test_continuation_closes_open_item_given_pydantic_events_with_enum_types(self):
        from litellm.types.llms.openai import (
            BaseLiteLLMOpenAIResponseObject,
            ContentPartAddedEvent,
            OutputItemAddedEvent,
            OutputTextDeltaEvent,
            ResponsesAPIStreamEvents,
        )

        handler = OpenAIResponsesHandler()
        open_item = GenericResponseOutputItem.model_validate(
            {"type": "message", "id": "msg_live", "status": "in_progress", "role": "assistant", "content": []}
        )
        yielded = [
            OutputItemAddedEvent(type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, output_index=0, item=open_item),
            ContentPartAddedEvent(
                type=ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
                item_id="msg_live",
                output_index=0,
                content_index=0,
                part=BaseLiteLLMOpenAIResponseObject.model_validate(
                    {"type": "output_text", "text": "", "annotations": []}
                ),
            ),
            OutputTextDeltaEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                item_id="msg_live",
                output_index=0,
                content_index=0,
                delta="partial ",
            ),
            OutputTextDeltaEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                item_id="msg_live",
                output_index=0,
                content_index=0,
                delta="text",
            ),
        ]
        payloads = self._payloads(
            handler.build_block_sse_chunks(
                self._exc(original_response=yielded), stream_started=True, responses_so_far=yielded
            )
        )
        types = [payload["type"] for payload in payloads]
        assert types[:3] == [
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
        ]
        assert payloads[0]["text"] == "partial text"
        assert payloads[2]["item"]["id"] == "msg_live"
        assert payloads[2]["item"]["status"] == "completed"
        assert payloads[2]["item"]["content"][0]["text"] == "partial text"
        assert types[3] == "response.output_item.added"
        assert payloads[3]["output_index"] == 1

    def test_continuation_closes_open_function_call_as_incomplete(self):
        handler = OpenAIResponsesHandler()
        yielded = [
            {"type": "response.created", "response": {"id": "resp_live", "model": "gpt-5.4-mini"}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "fc_live",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_1",
                    "name": "run_payment",
                    "arguments": "",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_live",
                "output_index": 0,
                "delta": '{"amount": 100}',
            },
        ]
        payloads = self._payloads(
            handler.build_block_sse_chunks(
                self._exc(original_response=yielded), stream_started=True, responses_so_far=yielded
            )
        )
        types = [payload["type"] for payload in payloads]
        assert types[0] == "response.output_item.done"
        closed = payloads[0]["item"]
        assert closed["id"] == "fc_live"
        assert closed["type"] == "function_call"
        assert closed["status"] == "incomplete"
        assert closed["name"] == "run_payment"
        assert "content" not in closed
        assert types[1] == "response.output_item.added"
        assert payloads[1]["output_index"] == 1
        assert types[-1] == "response.completed"

    def test_continuation_without_open_item_emits_no_closing_events(self):
        handler = OpenAIResponsesHandler()
        yielded = [
            {"type": "response.created", "response": {"id": "resp_live", "model": "gpt-5.4-mini"}},
            {"type": "response.in_progress", "response": {"id": "resp_live"}},
        ]
        payloads = self._payloads(
            handler.build_block_sse_chunks(
                self._exc(original_response=yielded), stream_started=True, responses_so_far=yielded
            )
        )
        types = [payload["type"] for payload in payloads]
        assert types[0] == "response.output_item.added"
        assert types[-1] == "response.completed"
        dones = [payload for payload in payloads if payload["type"] == "response.output_item.done"]
        assert len(dones) == 1
        assert dones[0]["item"]["content"][0]["text"] == "Blocked by policy."


class TestOpenAIResponsesHandlerStreamingScanKey:
    """get_streaming_scan_key mirrors what process_output_streaming_response would scan"""

    @staticmethod
    def _delta(sequence_number, text):
        return {
            "type": "response.output_text.delta",
            "sequence_number": sequence_number,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        }

    def test_no_events_yields_no_key(self):
        assert OpenAIResponsesHandler().get_streaming_scan_key([]) is None

    def test_key_accumulates_deltas_while_the_stream_is_open(self):
        from litellm.llms.base_llm.guardrail_translation.base_translation import StreamingScanKey

        key = OpenAIResponsesHandler().get_streaming_scan_key([self._delta(0, "hel"), self._delta(1, "lo")])
        assert key == StreamingScanKey(texts=("hello",))

    def test_typed_delta_events_accumulate_like_dicts(self):
        from litellm.types.llms.openai import OutputTextDeltaEvent

        events = [
            OutputTextDeltaEvent(
                type="response.output_text.delta",
                item_id="msg_1",
                output_index=0,
                content_index=0,
                delta=text,
                sequence_number=i,
            )
            for i, text in enumerate(("hel", "lo"))
        ]
        key = OpenAIResponsesHandler().get_streaming_scan_key(events)
        assert key.texts == ("hello",)
        assert key.stream_ended is False

    def test_events_without_text_leave_the_key_unchanged(self):
        handler = OpenAIResponsesHandler()
        events = [self._delta(0, "hi")]
        quiet = events + [{"type": "response.in_progress", "sequence_number": 1}]
        assert handler.get_streaming_scan_key(quiet) == handler.get_streaming_scan_key(events)

    @staticmethod
    def _completed(sequence_number, output):
        return {"type": "response.completed", "sequence_number": sequence_number, "response": {"output": output}}

    def test_completed_event_keys_on_the_final_output_text(self):
        handler = OpenAIResponsesHandler()
        message = {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
        open_key = handler.get_streaming_scan_key([self._delta(0, "hi")])
        ended_key = handler.get_streaming_scan_key([self._delta(0, "hi"), self._completed(1, [message])])
        assert ended_key.stream_ended is True
        assert ended_key == open_key

    def test_completed_event_with_a_function_call_changes_the_key(self):
        handler = OpenAIResponsesHandler()
        message = {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
        function_call = {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"}
        open_key = handler.get_streaming_scan_key([self._delta(0, "hi")])
        ended_key = handler.get_streaming_scan_key([self._delta(0, "hi"), self._completed(1, [message, function_call])])
        assert ended_key.texts == ("hi",)
        assert len(ended_key.tool_calls) == 1 and "get_weather" in ended_key.tool_calls[0]
        assert ended_key != open_key

    def test_completed_event_with_a_custom_tool_call_changes_the_key(self):
        handler = OpenAIResponsesHandler()
        message = {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}
        ended_key = handler.get_streaming_scan_key(
            [self._delta(0, "hi"), self._completed(1, [message, dict(CUSTOM_TOOL_CALL_ITEM)])]
        )
        rewritten_key = handler.get_streaming_scan_key(
            [self._delta(0, "hi"), self._completed(1, [message, {**CUSTOM_TOOL_CALL_ITEM, "input": "echo kumquat"}])]
        )
        assert ended_key.texts == ("hi",)
        assert len(ended_key.tool_calls) == 1 and "echo persimmon" in ended_key.tool_calls[0]
        assert rewritten_key != ended_key

    def test_completed_event_reads_every_output_text_part(self):
        from litellm.types.responses.main import CustomToolCallOutputItem, GenericResponseOutputItem, OutputText

        item = GenericResponseOutputItem(
            type="message",
            id="msg_1",
            status="completed",
            role="assistant",
            content=[
                OutputText(type="output_text", text="one", annotations=[]),
                OutputText(type="output_text", text="two", annotations=[]),
            ],
        )
        key = OpenAIResponsesHandler().get_streaming_scan_key([self._completed(0, [item])])
        assert key.texts == ("one", "two")

    def test_output_item_done_round_is_never_deduped(self):
        done = {"type": "response.output_item.done", "sequence_number": 1, "item": {"type": "function_call"}}
        assert OpenAIResponsesHandler().get_streaming_scan_key([self._delta(0, "hi"), done]) is None

    @pytest.mark.parametrize("terminal_type", ["response.incomplete", "response.failed"])
    def test_non_completed_terminal_envelopes_key_their_output_items(self, terminal_type):
        handler = OpenAIResponsesHandler()
        arguments_delta = {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 1,
            "item_id": "fc_1",
            "delta": '{"city":',
        }
        function_call = {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city":'}
        terminal = {
            "type": terminal_type,
            "sequence_number": 2,
            "response": {"id": "resp_1", "output": [function_call]},
        }
        mid_stream_key = handler.get_streaming_scan_key([arguments_delta])
        ended_key = handler.get_streaming_scan_key([arguments_delta, terminal])
        assert ended_key.stream_ended is True
        assert ended_key.tool_calls_in_flight is False
        assert len(ended_key.tool_calls) == 1
        assert ended_key != mid_stream_key

    def test_streamed_tool_call_events_flag_tool_calls_in_flight_until_the_stream_ends(self):
        handler = OpenAIResponsesHandler()
        added = {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather"},
        }
        arguments_delta = {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 2,
            "item_id": "fc_1",
            "delta": '{"city":',
        }
        function_call = {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"}
        assert handler.get_streaming_scan_key([self._delta(0, "hi")]).tool_calls_in_flight is False
        assert handler.get_streaming_scan_key([self._delta(0, "hi"), added]).tool_calls_in_flight is True
        assert handler.get_streaming_scan_key([self._delta(0, "hi"), arguments_delta]).tool_calls_in_flight is True
        ended_key = handler.get_streaming_scan_key([self._delta(0, "hi"), added, self._completed(3, [function_call])])
        assert ended_key.tool_calls_in_flight is False
        assert len(ended_key.tool_calls) == 1

    def test_released_stream_as_ended_keys_the_tool_call_the_client_already_received(self):
        handler = OpenAIResponsesHandler()
        added = {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": "",
            },
        }
        arguments_delta = {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 2,
            "item_id": "fc_1",
            "delta": '{"city": "Paris"',
        }
        ended_key = handler.get_streaming_scan_key(
            handler.released_stream_as_ended([self._delta(0, "hi"), added, arguments_delta])
        )
        assert ended_key.stream_ended is True
        assert ended_key.texts == ("hi",)
        assert len(ended_key.tool_calls) == 1 and "Paris" in ended_key.tool_calls[0], ended_key

    def test_released_stream_as_ended_leaves_a_text_only_stream_as_released(self):
        released = (self._delta(0, "hi"), self._delta(1, " there"))
        ended = OpenAIResponsesHandler().released_stream_as_ended(released)
        assert ended == released and all(a is b for a, b in zip(ended, released, strict=True))

    @staticmethod
    def _finished_function_call(sequence_number: int, item_id: str, city: str) -> tuple[dict[str, object], ...]:
        arguments = json.dumps({"city": city})
        pending = {"type": "function_call", "id": item_id, "call_id": "call_" + item_id, "name": "get_weather"}
        return (
            {
                "type": "response.output_item.added",
                "sequence_number": sequence_number,
                "item": {**pending, "arguments": ""},
            },
            {
                "type": "response.function_call_arguments.delta",
                "sequence_number": sequence_number + 1,
                "item_id": item_id,
                "delta": arguments,
            },
            {
                "type": "response.output_item.done",
                "sequence_number": sequence_number + 2,
                "item": {**pending, "arguments": arguments, "status": "completed"},
            },
        )

    def test_released_stream_as_ended_keys_every_tool_call_finished_before_the_disconnect(self):
        handler = OpenAIResponsesHandler()
        released = (
            self._delta(0, "hi"),
            *self._finished_function_call(1, "fc_1", "Paris"),
            *self._finished_function_call(4, "fc_2", "Rome"),
        )
        ended_key = handler.get_streaming_scan_key(handler.released_stream_as_ended(released))
        assert ended_key.stream_ended is True
        assert ended_key.texts == ("hi",)
        cities = tuple(
            city for fingerprint in ended_key.tool_calls for city in ("Paris", "Rome") if city in fingerprint
        )
        assert cities == ("Paris", "Rome"), ended_key

    def test_released_stream_as_ended_keys_a_message_whose_item_already_finished(self):
        handler = OpenAIResponsesHandler()
        message_done = {
            "type": "response.output_item.done",
            "sequence_number": 1,
            "item": {"type": "message", "id": "msg_1", "content": [{"type": "output_text", "text": "hi"}]},
        }
        ended_key = handler.get_streaming_scan_key(
            handler.released_stream_as_ended((self._delta(0, "hi"), message_done))
        )
        assert ended_key.stream_ended is True
        assert ended_key.texts == ("hi",)

    @pytest.mark.asyncio
    async def test_scan_of_a_stream_released_through_a_finished_tool_call_covers_its_text_too(self):
        handler = OpenAIResponsesHandler()
        guardrail = MockRecordingGuardrail(guardrail_name="test")
        released = (self._delta(0, "hi"), *self._finished_function_call(1, "fc_1", "Paris"))
        await handler.process_output_streaming_response(
            responses_so_far=list(handler.released_stream_as_ended(released)),
            guardrail_to_apply=guardrail,
            request_data={},
        )
        assert [inputs.get("texts") for inputs in guardrail.seen_inputs] == [["hi"]], guardrail.seen_inputs
        tool_calls = guardrail.seen_inputs[0].get("tool_calls") or []
        assert [call["function"]["arguments"] for call in tool_calls] == ['{"city": "Paris"}'], tool_calls

    @pytest.mark.asyncio
    async def test_a_tool_call_finished_mid_stream_reaches_the_guardrail_without_texts(self):
        guardrail: Final = MockRecordingGuardrail(guardrail_name="test")
        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[self._finished_function_call(1, "fc_1", "Paris")[-1]],
            guardrail_to_apply=guardrail,
            request_data={},
        )
        assert [
            (sorted(inputs), [call["function"]["arguments"] for call in inputs.get("tool_calls") or []])
            for inputs in guardrail.seen_inputs
        ] == [(["tool_calls"], ['{"city": "Paris"}'])]


class TestCompactionOutputSummaryReachesOutputGuardrails:
    SUMMARY: Final = "The user lives at 1 Secret Lane."

    @classmethod
    def _compaction_item(cls, summary: str | None = None) -> dict[str, str]:
        return {
            "type": "compaction",
            "id": "cmp_1",
            "encrypted_content": json.dumps({"type": "compaction", "content": summary or cls.SUMMARY}),
        }

    @staticmethod
    def _summary(item: object) -> str:
        encrypted_content: Final = item["encrypted_content"] if isinstance(item, dict) else item.encrypted_content
        return json.loads(encrypted_content)["content"]

    @staticmethod
    def _lane_masking_guardrail() -> CustomGuardrail:
        class MaskLane(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {
                    **inputs,
                    "texts": [text.replace("Secret Lane", "[MASKED]") for text in inputs.get("texts", [])],
                }

        return MaskLane(guardrail_name="mask-lane")

    @pytest.mark.asyncio
    async def test_non_streaming_summary_is_masked_inside_its_item(self) -> None:
        response: Final = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="claude-sonnet-5-5",
            object="response",
            status="completed",
            output=[self._compaction_item()],
        )

        result: Final = await OpenAIResponsesHandler().process_output_response(response, self._lane_masking_guardrail())

        assert self._summary(result.output[0]) == "The user lives at 1 [MASKED]."

    @pytest.mark.asyncio
    async def test_spreading_one_rewrite_over_message_text_leaves_the_summary_alone(self) -> None:
        response: Final = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="claude-sonnet-5-5",
            object="response",
            status="completed",
            output=[
                self._compaction_item(),
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "first", "annotations": []},
                        {"type": "refusal", "refusal": "second"},
                    ],
                },
            ],
        )

        await OpenAIResponsesHandler().spread_text_rewrite(response, "rewritten")

        assert self._summary(response.output[0]) == self.SUMMARY
        assert [response.output[1].content[0].text, response.output[1].content[1].refusal] == ["rewritten", ""]

    @pytest.mark.asyncio
    async def test_ended_stream_summary_is_masked_in_the_done_item_and_the_envelope(self) -> None:
        events: Final = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**self._compaction_item(), "encrypted_content": ""},
            },
            {"type": "response.output_item.done", "output_index": 0, "item": self._compaction_item()},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "created_at": 1,
                    "model": "claude-sonnet-5-5",
                    "output": [self._compaction_item()],
                    "status": "completed",
                },
            },
        ]

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=self._lane_masking_guardrail(),
            deliver_ended_stream_rewrites=True,
        )

        assert self._summary(events[1]["item"]) == "The user lives at 1 [MASKED]."
        assert self._summary(events[2]["response"]["output"][0]) == "The user lives at 1 [MASKED]."

    @pytest.mark.asyncio
    async def test_a_blocking_guardrail_rejects_a_finished_compaction_item_mid_stream(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await OpenAIResponsesHandler().process_output_streaming_response(
                responses_so_far=[
                    {"type": "response.output_item.done", "output_index": 0, "item": self._compaction_item()}
                ],
                guardrail_to_apply=MockGuardrail(guardrail_name="block"),
            )

        assert exc_info.value.detail["texts"] == [self.SUMMARY]

    def test_a_changed_summary_changes_the_ended_stream_scan_key(self) -> None:
        handler: Final = OpenAIResponsesHandler()

        def ended_key(summary: str) -> object:
            return handler.get_streaming_scan_key(
                [{"type": "response.completed", "response": {"output": [self._compaction_item(summary)]}}]
            )

        assert ended_key(self.SUMMARY) != ended_key("The user lives elsewhere.")


def stream_part(part: object) -> dict:
    return part if isinstance(part, dict) else part.model_dump()


class PersimmonTextMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="mask-persimmon")
        self.scanned_texts: list[str] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts = inputs.get("texts", [])
        self.scanned_texts.extend(texts)
        return {**inputs, "texts": [text.replace("persimmon", "[MASKED]") for text in texts]}


class RecordingScanCountGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="count-scans")
        self.scans = 0

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.scans += 1
        return inputs


class OneEndTextGuardrail(PersimmonTextMaskingGuardrail):
    def scans_each_text_separately(self) -> bool:
        return False


class FirstTextReturningGuardrail(PersimmonTextMaskingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        first_text: Final = inputs.get("texts", [])[0]
        self.scanned_texts.append(first_text)
        return {**inputs, "texts": [first_text.replace("persimmon", "[MASKED]")]}


class FirstTextOnlyGuardrail(FirstTextReturningGuardrail):
    def scans_each_text_separately(self) -> bool:
        return False


class LastTextOnlyGuardrail(OneEndTextGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        last_text: Final = inputs.get("texts", [])[-1]
        self.scanned_texts.append(last_text)
        return {**inputs, "texts": [last_text.replace("persimmon", "[MASKED]")]}


class CallRecordingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="record-calls")
        self.calls: list[GenericGuardrailAPIInputs] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.calls.append(inputs)
        return inputs


class PerTextRecordingGuardrail(CallRecordingGuardrail):
    def scans_each_text_separately(self) -> bool:
        return False


class LastTextScanningGuardrail(OneEndTextGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts", [])
        self.scanned_texts.append(texts[-1])
        return {**inputs, "texts": [*texts[:-1], texts[-1].replace("persimmon", "[MASKED]")]}


class ResponseSnapshotGuardrail(PersimmonTextMaskingGuardrail):
    def __init__(self) -> None:
        super().__init__()
        self.response_snapshots: list[str] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.response_snapshots.append(json.dumps(request_data["response"]))
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


class FixedOutputGuardrail(CustomGuardrail):
    def __init__(self, output: GenericGuardrailAPIInputs) -> None:
        super().__init__(guardrail_name="fixed-output")
        self.output = output

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return self.output


def _sent(events: object) -> str:
    return json.dumps(events, default=lambda value: value.model_dump())


def _openai_reasoning_item(*summaries: str) -> dict:
    return {
        "id": "rs_1",
        "type": "reasoning",
        "content": [],
        "encrypted_content": "gAAAAABopaque-persimmon",
        "summary": [{"type": "summary_text", "text": summary} for summary in summaries],
    }


def _message_item(text: str = "the fruit is a persimmon") -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _thinking_blob(*thinking: str) -> str:
    blocks = [{"type": "thinking", "thinking": text, "signature": f"sig{i}"} for i, text in enumerate(thinking)]
    return json.dumps([*blocks, {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ="}], separators=(",", ":"))


def _claude_reasoning_item(text: str = "I think of a persimmon", blob: str | None = None) -> dict:
    return {
        "id": "rs_1",
        "type": "reasoning",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
        "encrypted_content": _thinking_blob(text) if blob is None else blob,
    }


def _provider_fields(*thinking: str) -> dict:
    blocks = [{"type": "thinking", "thinking": text, "signature": f"sig{i}"} for i, text in enumerate(thinking)]
    return {"citations": None, "thinking_blocks": [*blocks, {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ="}]}


def _response(*output: object) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_1", created_at=1, model="test-model", object="response", status="completed", output=list(output)
    )


def _completed_event(*output: object) -> dict:
    return {"type": "response.completed", "response": {"id": "resp_1", "model": "test-model", "output": list(output)}}


def _openai_stream_events() -> list[dict]:
    added_part = {"type": "summary_text", "text": ""}
    done_part = {"type": "summary_text", "text": "I think of a persimmon"}
    position = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
    return [
        {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_1", "type": "reasoning"}},
        {"type": "response.reasoning_summary_part.added", **position, "part": added_part},
        {"type": "response.reasoning_summary_text.delta", **position, "delta": "I think of a pers"},
        {"type": "response.reasoning_summary_text.delta", **position, "delta": "immon"},
        {"type": "response.reasoning_summary_text.done", **position, "text": "I think of a persimmon"},
        {"type": "response.reasoning_summary_part.done", **position, "part": done_part},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": _openai_reasoning_item("I think of a persimmon"),
        },
        _completed_event(_openai_reasoning_item("I think of a persimmon"), _message_item()),
    ]


def _claude_stream_events() -> list[dict]:
    delta = {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0}
    position = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
    done_item = {
        "id": "rs_1",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "I think of a persimmon"}],
    }
    return [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "status": "in_progress"},
        },
        {**delta, "delta": "I think of a persimmon"},
        {"type": "response.reasoning_summary_text.done", **position, "text": "I think of a persimmon"},
        {
            "type": "response.reasoning_summary_part.done",
            **position,
            "part": {"type": "summary_text", "text": "I think of a persimmon"},
        },
        {"type": "response.output_item.done", "output_index": 0, "item": done_item},
        _completed_event(_claude_reasoning_item(), _message_item()),
    ]


def _cut_short_stream_events() -> list[dict]:
    summary = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
    text = {"item_id": "msg_1", "output_index": 1, "content_index": 0}
    return [
        {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_1", "type": "reasoning"}},
        {"type": "response.reasoning_summary_text.delta", **summary, "delta": "I think of a pers"},
        {"type": "response.reasoning_summary_text.delta", **summary, "delta": "immon"},
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": []},
        },
        {"type": "response.output_text.delta", **text, "delta": "a persimmon"},
    ]


def _envelope_missing_the_streamed_answer() -> list[dict]:
    return [
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "I think of a fig",
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 0,
            "delta": "the persimmon",
        },
        {
            "type": "response.incomplete",
            "response": {"id": "resp_1", "output": [_openai_reasoning_item("I think of a fig")]},
        },
    ]


async def _deliver(events: list, guardrail: CustomGuardrail | None = None) -> list:
    return await OpenAIResponsesHandler().process_output_streaming_response(
        responses_so_far=events,
        guardrail_to_apply=guardrail or PersimmonTextMaskingGuardrail(),
        deliver_ended_stream_rewrites=True,
    )


class TestReasoningOutputReachesOutputGuardrails:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "item",
        [
            _openai_reasoning_item("I think of a persimmon"),
            ResponseReasoningItem.model_validate(_openai_reasoning_item("I think of a persimmon")),
            BaseLiteLLMOpenAIResponseObject.model_validate(_openai_reasoning_item("I think of a persimmon")),
        ],
        ids=["dict", "sdk-model", "litellm-model"],
    )
    async def test_summary_is_masked_on_a_non_streaming_response(self, item: object) -> None:
        response: Final = {"output": [copy.deepcopy(item), _message_item()]}

        await OpenAIResponsesHandler().process_output_response(response, PersimmonTextMaskingGuardrail())

        summary_part: Final = (
            response["output"][0]["summary"][0]
            if isinstance(item, dict)
            else stream_part(response["output"][0].summary[0])
        )
        assert summary_part["text"] == "I think of a [MASKED]"
        assert response["output"][1]["content"][0]["text"] == "the fruit is a [MASKED]"

    @pytest.mark.asyncio
    async def test_a_pydantic_response_gets_its_summary_masked(self) -> None:
        response: Final = _response(_openai_reasoning_item("I think of a persimmon"), _message_item())

        await OpenAIResponsesHandler().process_output_response(response, PersimmonTextMaskingGuardrail())

        assert "persimmon" not in response.output[1].model_dump_json()
        assert "I think of a [MASKED]" in str(response.output[0])

    @pytest.mark.asyncio
    async def test_a_text_held_in_several_fields_is_scanned_once_and_masked_in_each(self) -> None:
        text: Final = "I think of a persimmon"
        response: Final = {
            "output": [
                {
                    "type": "reasoning",
                    "content": [{"type": "output_text", "text": text}],
                    "encrypted_content": json.dumps([{"type": "thinking", "thinking": text, "signature": "sig"}]),
                },
                _message_item(),
            ],
            "provider_specific_fields": _provider_fields(text),
        }
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await OpenAIResponsesHandler().process_output_response(response, guardrail)

        assert guardrail.scanned_texts == ["the fruit is a persimmon", text]
        assert "persimmon" not in json.dumps(response)
        assert json.loads(response["output"][0]["encrypted_content"])[0]["signature"] == "sig"

    @pytest.mark.asyncio
    async def test_every_summary_part_keeps_its_own_masked_text(self) -> None:
        response: Final = {"output": [_openai_reasoning_item("a persimmon", "", "the persimmon again")]}

        await OpenAIResponsesHandler().process_output_response(response, PersimmonTextMaskingGuardrail())

        assert [part["text"] for part in response["output"][0]["summary"]] == ["a [MASKED]", "", "the [MASKED] again"]

    @pytest.mark.asyncio
    async def test_an_sdk_item_gets_its_reasoning_content_masked(self) -> None:
        item: Final = ResponseReasoningItem.model_validate(
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "a persimmon"}],
            }
        )

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, PersimmonTextMaskingGuardrail())

        assert item.content[0].text == "a [MASKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "build_item",
        [_claude_reasoning_item, lambda: GenericResponseOutputItem.model_validate(_claude_reasoning_item())],
        ids=["dict", "generic-output-item"],
    )
    async def test_claude_content_and_blob_are_masked_and_the_signature_survives(
        self, build_item: Callable[[], object]
    ) -> None:
        item: Final = build_item()

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, PersimmonTextMaskingGuardrail())

        fields: Final = item if isinstance(item, dict) else item.model_dump()
        assert fields["content"][0]["text"] == "I think of a [MASKED]"
        assert json.loads(fields["encrypted_content"]) == [
            {"type": "thinking", "thinking": "I think of a [MASKED]", "signature": "sig0"},
            {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ="},
        ]
        assert decode_thinking_blocks(fields["encrypted_content"]) is not None

    @pytest.mark.asyncio
    async def test_a_blob_with_several_blocks_masks_only_the_blocks_that_changed(self) -> None:
        blob: Final = _thinking_blob("clean thought", "a persimmon")
        item: Final = _claude_reasoning_item("clean thought a persimmon", blob)

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, PersimmonTextMaskingGuardrail())

        assert [block.get("thinking") for block in json.loads(item["encrypted_content"])] == [
            "clean thought",
            "a [MASKED]",
            None,
        ]

    @pytest.mark.asyncio
    async def test_a_blob_stays_byte_identical_when_no_thinking_text_changed(self) -> None:
        blob: Final = json.dumps([{"type": "thinking", "thinking": "clean thought", "signature": "sig"}], indent=2)
        item: Final = _claude_reasoning_item("clean thought", blob)

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, PersimmonTextMaskingGuardrail())

        assert item["encrypted_content"] == blob

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "blob",
        [
            "gAAAAABopaque-persimmon",
            json.dumps([{"type": "thinking", "thinking": "a persimmon"}]),
            json.dumps({"type": "thinking", "thinking": "a persimmon", "signature": "sig"}),
        ],
        ids=["provider-ciphertext", "unverifiable-block", "json-object"],
    )
    async def test_an_opaque_blob_is_never_touched_or_scanned(self, blob: str) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()
        item: Final = _claude_reasoning_item("clean thought", blob)

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, guardrail)

        assert item["encrypted_content"] == blob
        assert guardrail.scanned_texts == ["clean thought"]

    @pytest.mark.asyncio
    async def test_an_affinity_wrapped_blob_is_masked_inside_its_wrap(self) -> None:
        wrapped: Final = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
            _thinking_blob("a persimmon"), "m1"
        )
        item: Final = _claude_reasoning_item("a persimmon", wrapped)

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, PersimmonTextMaskingGuardrail())

        model_id, unwrapped = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(item["encrypted_content"])
        assert model_id == "m1"
        assert json.loads(unwrapped)[0] == {"type": "thinking", "thinking": "a [MASKED]", "signature": "sig0"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("typed", [False, True], ids=["dict", "pydantic"])
    async def test_provider_field_thinking_text_is_masked_and_keeps_its_signature(self, typed: bool) -> None:
        payload: Final = {
            **_completed_event(_message_item())["response"],
            "created_at": 1,
            "provider_specific_fields": _provider_fields("a persimmon", "a fig"),
        }
        response: Final = ResponsesAPIResponse.model_validate(payload) if typed else payload

        await OpenAIResponsesHandler().process_output_response(response, PersimmonTextMaskingGuardrail())

        fields: Final = response.provider_specific_fields if typed else response["provider_specific_fields"]
        assert fields == _provider_fields("a [MASKED]", "a fig")

    @pytest.mark.asyncio
    async def test_provider_field_thinking_is_masked_when_the_output_is_empty(self) -> None:
        response: Final = {"output": [], "provider_specific_fields": _provider_fields("a persimmon")}

        await OpenAIResponsesHandler().process_output_response(response, PersimmonTextMaskingGuardrail())

        assert response["provider_specific_fields"] == _provider_fields("a [MASKED]")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "fields",
        [None, {"citations": None, "thinking_blocks": None}, _provider_fields("")],
        ids=["no-fields", "no-blocks", "empty-text"],
    )
    async def test_provider_fields_without_thinking_text_are_left_alone(self, fields: dict | None) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()
        response: Final = {"output": [_message_item("a fig")], "provider_specific_fields": copy.deepcopy(fields)}

        await OpenAIResponsesHandler().process_output_response(response, guardrail)

        assert response["provider_specific_fields"] == fields
        assert guardrail.scanned_texts == ["a fig"]

    @pytest.mark.asyncio
    async def test_a_stream_envelope_masks_provider_field_thinking_text(self) -> None:
        events: Final = _claude_stream_events()
        events[-1]["response"]["provider_specific_fields"] = _provider_fields("I think of a persimmon")

        await _deliver(events)

        assert events[-1]["response"]["provider_specific_fields"] == _provider_fields("I think of a [MASKED]")
        assert "persimmon" not in _sent(events)

    @pytest.mark.asyncio
    async def test_a_provider_field_rewrite_leaves_the_stream_events_as_they_were(self) -> None:
        item_done: Final = {"type": "response.output_item.done", "output_index": 0, "item": _message_item("a fig")}
        completed: Final = _completed_event(_message_item("a fig"))
        completed["response"]["provider_specific_fields"] = _provider_fields("a persimmon")

        await _deliver([item_done, completed])

        assert item_done["item"] == _message_item("a fig")
        assert completed["response"]["provider_specific_fields"] == _provider_fields("a [MASKED]")

    @pytest.mark.asyncio
    async def test_a_provider_field_rewrite_reaches_an_earlier_envelope(self) -> None:
        earlier: Final = {
            "type": "response.in_progress",
            "response": {"id": "resp_1", "output": [], "provider_specific_fields": _provider_fields("a persimmon")},
        }
        completed: Final = _completed_event()
        completed["response"]["provider_specific_fields"] = _provider_fields("a persimmon")

        await _deliver([earlier, completed])

        assert earlier["response"]["provider_specific_fields"] == _provider_fields("a [MASKED]")

    @pytest.mark.asyncio
    async def test_a_streamed_answer_in_the_envelope_is_scanned_once(self) -> None:
        guardrail: Final = CallRecordingGuardrail()
        delta: Final = {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "a fig",
        }

        await _deliver([delta, _completed_event(_message_item("a fig"))], guardrail)

        assert [call["texts"] for call in guardrail.calls] == [["a fig"]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "named_model"),
        [("test-model", {"model": "test-model"}), ("", {}), (7, {})],
        ids=["named", "empty", "not-a-string"],
    )
    async def test_a_reasoning_call_names_only_a_real_model(self, model: object, named_model: dict) -> None:
        guardrail: Final = CallRecordingGuardrail()

        await OpenAIResponsesHandler().process_output_response(
            {"model": model, "output": [_openai_reasoning_item("a fig")]}, guardrail
        )

        assert guardrail.calls == [{"texts": ["a fig"], **named_model}]

    @pytest.mark.asyncio
    async def test_a_reasoning_call_keeps_what_the_caller_put_in_request_data(self) -> None:
        request_data: Final = {"response": "from the caller", "litellm_metadata": {"team": "from the caller"}}

        await OpenAIResponsesHandler().process_output_response(
            {"output": [_openai_reasoning_item("a fig")]},
            CallRecordingGuardrail(),
            request_data=request_data,
            user_api_key_dict=UserAPIKeyAuth(user_id="someone-else"),
        )

        assert request_data["response"] == "from the caller"
        assert request_data["litellm_metadata"]["team"] == "from the caller"

    @pytest.mark.asyncio
    async def test_a_reasoning_only_match_reaches_a_blocking_guardrail(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await OpenAIResponsesHandler().process_output_response(
                {"output": [_openai_reasoning_item("a persimmon")]}, MockGuardrail(guardrail_name="block")
            )

        assert exc_info.value.detail["texts"] == ["a persimmon"]

    @pytest.mark.asyncio
    async def test_openai_stream_masks_every_event_that_carries_the_summary(self) -> None:
        events: Final = _openai_stream_events()

        await _deliver(events)

        assert events[1]["part"]["text"] == ""
        assert [event["delta"] for event in events[2:4]] == ["I think of a [MASKED]", ""]
        assert events[4]["text"] == "I think of a [MASKED]"
        assert events[5]["part"]["text"] == "I think of a [MASKED]"
        assert events[6]["item"]["summary"][0]["text"] == "I think of a [MASKED]"
        assert events[7]["response"]["output"][0]["summary"][0]["text"] == "I think of a [MASKED]"
        assert "persimmon" not in _sent(events).replace("gAAAAABopaque-persimmon", "")
        assert events[6]["item"]["encrypted_content"] == "gAAAAABopaque-persimmon"

    @pytest.mark.asyncio
    async def test_typed_stream_events_take_the_summary_mask(self) -> None:
        position: Final = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
        done_part: Final = BaseLiteLLMOpenAIResponseObject(type="summary_text", text="a persimmon")
        added: Final = ResponsePartAddedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_PART_ADDED,
            part={"type": "summary_text", "text": ""},
            **position,
        )
        delta: Final = ReasoningSummaryTextDeltaEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA, delta="a persimmon", **position
        )
        text_done: Final = ReasoningSummaryTextDoneEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DONE,
            text="a persimmon",
            sequence_number=2,
            **position,
        )
        part_done: Final = ReasoningSummaryPartDoneEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_PART_DONE,
            part=done_part,
            sequence_number=3,
            **position,
        )
        item_done: Final = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            item=BaseLiteLLMOpenAIResponseObject.model_validate(_openai_reasoning_item("a persimmon")),
        )

        await _deliver(
            [added, delta, text_done, part_done, item_done, _completed_event(_openai_reasoning_item("a persimmon"))]
        )

        assert added.part["text"] == ""
        assert delta.delta == "a [MASKED]"
        assert text_done.text == "a [MASKED]"
        assert part_done.part.text == "a [MASKED]"
        assert stream_part(item_done.item.summary[0])["text"] == "a [MASKED]"

    @pytest.mark.asyncio
    async def test_claude_stream_without_a_summary_index_on_its_delta_takes_the_content_rewrite(self) -> None:
        events: Final = _claude_stream_events()

        await _deliver(events)

        assert "summary_index" not in events[1]
        assert events[1]["delta"] == "I think of a [MASKED]"
        assert events[2]["text"] == "I think of a [MASKED]"
        assert events[3]["part"]["text"] == "I think of a [MASKED]"
        assert events[4]["item"]["summary"][0]["text"] == "I think of a [MASKED]"
        reasoning: Final = events[5]["response"]["output"][0]
        assert reasoning["content"][0]["text"] == "I think of a [MASKED]"
        assert json.loads(reasoning["encrypted_content"])[0]["signature"] == "sig0"
        assert "persimmon" not in _sent(events)

    @pytest.mark.asyncio
    async def test_a_summary_rewrite_stays_on_its_own_part_and_item(self) -> None:
        def part_events(output_index: int, summary_index: int, text: str) -> list[dict]:
            position = {"output_index": output_index, "summary_index": summary_index}
            return [
                {"type": "response.reasoning_summary_text.delta", **position, "delta": text},
                {"type": "response.reasoning_summary_text.done", **position, "text": text},
            ]

        stream: Final = [
            *part_events(0, 0, "clean first"),
            *part_events(0, 1, "a persimmon"),
            *part_events(1, 0, "clean other"),
        ]
        events: Final = [
            *stream,
            _completed_event(
                _openai_reasoning_item("clean first", "a persimmon"), _openai_reasoning_item("clean other")
            ),
        ]

        await _deliver(events)

        assert [event.get("delta", event.get("text")) for event in events[:-1]] == [
            "clean first",
            "clean first",
            "a [MASKED]",
            "a [MASKED]",
            "clean other",
            "clean other",
        ]

    @pytest.mark.asyncio
    async def test_a_summary_part_announced_with_text_is_masked_too(self) -> None:
        added: Final = {
            "type": "response.reasoning_summary_part.added",
            "output_index": 0,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "a persimmon"},
        }

        await _deliver([added, _completed_event(_openai_reasoning_item("a persimmon"))])

        assert added["part"]["text"] == "a [MASKED]"

    @pytest.mark.asyncio
    async def test_reasoning_text_events_that_parse_as_generic_events_take_the_mask(self) -> None:
        position: Final = {"item_id": "rs_1", "output_index": 0, "content_index": 0}
        deltas: Final = [
            GenericEvent(type="response.reasoning_text.delta", delta=delta, **position) for delta in ("a pers", "immon")
        ]
        done: Final = GenericEvent(type="response.reasoning_text.done", text="a persimmon", **position)
        part_done: Final = ContentPartDoneEvent(
            type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
            part=ContentPartDonePartReasoningText(type="reasoning_text", text="a persimmon"),
            **position,
        )
        sdk_part_done: Final = GenericEvent(
            type="response.content_part.done",
            part={"type": "reasoning_text", "text": "a persimmon"},
            **position,
        )
        item: Final = {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "a persimmon"}],
        }
        item_done: Final = {"type": "response.output_item.done", "output_index": 0, "item": copy.deepcopy(item)}

        await _deliver([*deltas, done, part_done, sdk_part_done, item_done, _completed_event(item)])

        assert [event.delta for event in deltas] == ["a [MASKED]", ""]
        assert done.text == "a [MASKED]"
        assert part_done.part.text == "a [MASKED]"
        assert sdk_part_done.part["text"] == "a [MASKED]"
        assert item_done["item"]["content"][0]["text"] == "a [MASKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("event_type", ["response.content_part.added", "response.content_part.done"])
    @pytest.mark.parametrize(
        "part",
        [
            {"type": "reasoning_text", "reasoning": "a persimmon"},
            {"type": "reasoning_text", "reasoning": "a persimmon", "text": "a persimmon"},
        ],
    )
    async def test_a_reasoning_part_that_carries_its_text_under_reasoning_is_masked(
        self, event_type: str, part: dict[str, str]
    ) -> None:
        event: Final = {"type": event_type, "output_index": 0, "content_index": 0, "part": dict(part)}
        item: Final = {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "a persimmon"}],
        }

        await _deliver([event, _completed_event(item)])

        assert event["part"] == {key: ("a [MASKED]" if key != "type" else value) for key, value in part.items()}

    @pytest.mark.asyncio
    async def test_a_reasoning_part_done_event_with_no_part_does_not_stop_the_mask(self) -> None:
        position: Final = {"item_id": "rs_1", "output_index": 0, "content_index": 0}
        done: Final = {"type": "response.reasoning_text.done", "text": "a persimmon", **position}
        part_done: Final = {"type": "response.content_part.done", **position}
        item: Final = {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "a persimmon"}],
        }

        await _deliver([part_done, done, _completed_event(item)])

        assert done["text"] == "a [MASKED]"

    @pytest.mark.asyncio
    async def test_a_reasoning_part_announced_with_text_is_masked_and_an_empty_one_stays_empty(self) -> None:
        announced: Final = ContentPartAddedEvent(
            type=ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
            item_id="rs_1",
            output_index=0,
            content_index=0,
            part=ContentPartDonePartReasoningText(type="reasoning_text", text="a persimmon"),
        )
        announced_empty: Final = {
            "type": "response.content_part.added",
            "item_id": "rs_1",
            "output_index": 0,
            "content_index": 1,
            "part": {"type": "reasoning_text", "text": ""},
        }
        item: Final = {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [],
            "content": [
                {"type": "reasoning_text", "text": "a persimmon"},
                {"type": "reasoning_text", "text": "another persimmon"},
            ],
        }

        await _deliver([announced, announced_empty, _completed_event(item)])

        assert announced.part.text == "a [MASKED]"
        assert announced_empty["part"]["text"] == ""

    @pytest.mark.asyncio
    async def test_a_message_rewrite_never_lands_on_a_reasoning_item_at_the_same_index(self) -> None:
        reasoning_done: Final = {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "content": [{"type": "reasoning_text", "text": "clean"}]},
        }

        await _deliver([reasoning_done, _completed_event(_message_item())])

        assert reasoning_done["item"]["content"][0]["text"] == "clean"

    @pytest.mark.asyncio
    async def test_a_reasoning_rewrite_never_lands_on_a_message_at_the_same_index(self) -> None:
        message_done: Final = {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": _message_item("clean answer"),
        }

        await _deliver([message_done, _completed_event(_openai_reasoning_item("a persimmon"))])

        assert message_done["item"]["content"][0]["text"] == "clean answer"

    @pytest.mark.asyncio
    async def test_a_stream_with_no_terminal_event_masks_each_part_where_it_streamed(self) -> None:
        events: Final = _cut_short_stream_events()
        count_before: Final = len(events)

        result: Final = await _deliver(events)

        assert result is events
        assert len(events) == count_before
        assert [events[1]["delta"], events[2]["delta"]] == ["I think of a [MASKED]", ""]
        assert events[4]["delta"] == "a [MASKED]"
        assert "persimmon" not in _sent(events)

    @pytest.mark.asyncio
    async def test_a_cut_short_stream_with_no_guardrail_finding_is_left_alone(self) -> None:
        events: Final = _cut_short_stream_events()
        untouched: Final = copy.deepcopy(events)

        class Passthrough(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return inputs

        await _deliver(events, Passthrough(guardrail_name="pass"))

        assert events == untouched

    @pytest.mark.asyncio
    async def test_a_finished_reasoning_item_with_no_terminal_event_is_masked(self) -> None:
        events: Final = [
            {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_1", "type": "reasoning"}},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": _openai_reasoning_item("a persimmon"),
            },
        ]

        await _deliver(events)

        assert events[1]["item"]["summary"][0]["text"] == "a [MASKED]"
        assert events[1]["item"]["encrypted_content"] == "gAAAAABopaque-persimmon"

    @pytest.mark.asyncio
    async def test_a_summary_part_only_the_finished_item_holds_is_masked_with_no_terminal_event(self) -> None:
        position: Final = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
        events: Final = [
            {"type": "response.reasoning_summary_text.done", **position, "text": "a fig"},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": _openai_reasoning_item("a fig", "a persimmon"),
            },
        ]

        await _deliver(events)

        assert [part["text"] for part in events[1]["item"]["summary"]] == ["a fig", "a [MASKED]"]

    @pytest.mark.asyncio
    async def test_a_second_summary_part_with_no_terminal_event_keeps_its_place(self) -> None:
        position: Final = {"item_id": "rs_1", "output_index": 0}
        events: Final = [
            {"type": "response.reasoning_summary_text.done", **position, "summary_index": 1, "text": "a persimmon"},
        ]

        await _deliver(events)

        assert events[0]["text"] == "a [MASKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("event_type", "field"),
        [("response.reasoning_text.delta", "delta"), ("response.reasoning_text.done", "text")],
        ids=["delta", "done"],
    )
    async def test_reasoning_text_with_no_terminal_event_is_masked(self, event_type: str, field: str) -> None:
        events: Final = [
            {
                "type": event_type,
                "item_id": "rs_1",
                "output_index": 0,
                "content_index": 0,
                field: "a persimmon",
            },
        ]

        await _deliver(events)

        assert events[0][field] == "a [MASKED]"

    @pytest.mark.asyncio
    async def test_a_cut_short_stream_is_only_scanned_when_no_rewrite_delivery_was_asked_for(self) -> None:
        events: Final = _cut_short_stream_events()
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=events, guardrail_to_apply=guardrail
        )

        assert events == _cut_short_stream_events()
        assert guardrail.scanned_texts == ["I think of a persimmona persimmon"]

    @pytest.mark.asyncio
    async def test_a_finished_tool_call_next_to_streamed_reasoning_reaches_the_guardrail(self) -> None:
        guardrail: Final = ToolCallRecordingGuardrail("record-tools")
        events: Final = [
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "delta": "a persimmon",
            },
            {
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup_fruit",
                    "arguments": '{"fruit":"fig"}',
                },
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 2,
                "content_index": 0,
                "delta": "a fig",
            },
        ]

        await _deliver(events, guardrail)

        assert [call["function"]["name"] for call in guardrail.seen_tool_calls] == ["lookup_fruit"]

    @pytest.mark.asyncio
    async def test_a_failed_envelope_with_no_output_still_masks_the_streamed_reasoning(self) -> None:
        events: Final = [
            *_cut_short_stream_events(),
            {"type": "response.failed", "response": {"id": "resp_1", "output": []}},
        ]

        await _deliver(events)

        assert events[1]["delta"] == "I think of a [MASKED]"
        assert events[4]["delta"] == "a [MASKED]"
        assert events[-1] == {"type": "response.failed", "response": {"id": "resp_1", "output": []}}

    @pytest.mark.asyncio
    async def test_a_failed_envelope_with_no_output_masks_a_stream_of_only_reasoning(self) -> None:
        events: Final = [
            *_cut_short_stream_events()[:3],
            {"type": "response.failed", "response": {"id": "resp_1", "output": []}},
        ]

        await _deliver(events)

        assert events[1]["delta"] == "I think of a [MASKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outside_position",
        [
            {"item_id": "rs_2", "output_index": 1, "summary_index": 0},
            {"item_id": "rs_1", "output_index": 0, "summary_index": 1},
        ],
        ids=["another-item", "another-summary-part"],
    )
    async def test_reasoning_a_partial_envelope_lacks_is_scanned_and_masked(self, outside_position: dict) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()
        delta: Final = {"type": "response.reasoning_summary_text.delta", "delta": "a persimmon"}
        envelope: Final = {"id": "resp_1", "output": [_openai_reasoning_item("a persimmon")]}
        events: Final = [
            {**delta, "item_id": "rs_1", "output_index": 0, "summary_index": 0},
            {**delta, **outside_position},
            {"type": "response.incomplete", "response": envelope},
        ]

        await _deliver(events, guardrail)

        assert guardrail.scanned_texts == ["a persimmon", "a persimmon"]
        assert [event["delta"] for event in events[:2]] == ["a [MASKED]", "a [MASKED]"]
        assert envelope["output"] == [_openai_reasoning_item("a [MASKED]")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "events",
        [
            _claude_stream_events(),
            [
                *_claude_stream_events()[:4],
                {"type": "response.output_item.done", "output_index": 0, "item": _claude_reasoning_item()},
                _claude_stream_events()[5],
            ],
        ],
        ids=["summary-only-item", "signed-item"],
    )
    async def test_a_claude_stream_whose_envelope_holds_its_reasoning_scans_it_once(self, events: list[dict]) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await _deliver(events, guardrail)

        assert guardrail.scanned_texts == ["the fruit is a persimmon", "I think of a persimmon"]

    @pytest.mark.asyncio
    async def test_a_tool_call_between_reasoning_and_the_answer_keeps_every_text_in_place(self) -> None:
        function_call: Final = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup_fruit",
            "arguments": '{"fruit":"fig"}',
        }
        events: Final = [
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "delta": "a persimmon",
            },
            {"type": "response.output_item.done", "output_index": 1, "item": function_call},
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 2,
                "content_index": 0,
                "delta": "the persimmon",
            },
        ]

        await _deliver(events)

        assert events[0]["delta"] == "a [MASKED]"
        assert events[2]["delta"] == "the [MASKED]"

    @pytest.mark.asyncio
    async def test_unplaceable_answer_text_next_to_reasoning_fails_open(self) -> None:
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        events: Final = [
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "delta": "a persimmon",
            },
            {"type": "response.output_text.delta", "output_index": 1, "delta": "a persimmon"},
        ]

        with pytest.raises(UndeliverableStreamRewrite):
            await _deliver(events)
        assert [event["delta"] for event in events] == ["a persimmon", "a persimmon"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stray_event",
        [
            {
                "type": "response.code_interpreter_call_code.delta",
                "item_id": "ci_1",
                "output_index": 1,
                "delta": "the persimmon",
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_never_announced",
                "output_index": 1,
                "delta": "the persimmon",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "the persimmon",
            },
            {"type": "response.reasoning_text.delta", "item_id": "rs_2", "output_index": 1, "delta": "the persimmon"},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_2", "delta": "the persimmon"},
        ],
        ids=[
            "code-interpreter",
            "unannounced-tool-call",
            "answer-at-the-reasoning-index",
            "reasoning-text-with-no-content-index",
            "summary-with-no-output-index",
        ],
    )
    async def test_text_a_released_envelope_cannot_hold_is_still_scanned_and_fails_open(
        self, stray_event: dict
    ) -> None:
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        guardrail: Final = PersimmonTextMaskingGuardrail()
        reasoning: Final = {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "delta": "I think of a fig ",
        }

        with pytest.raises(UndeliverableStreamRewrite):
            await _deliver([reasoning, stray_event], guardrail)

        assert guardrail.scanned_texts == ["I think of a fig the persimmon"]

    @pytest.mark.asyncio
    async def test_a_refusal_streamed_next_to_reasoning_carries_the_mask(self) -> None:
        events: Final = [
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "delta": "I think of a fig ",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_1",
                "output_index": 1,
                "content_index": 0,
                "delta": "the persimmon",
            },
        ]

        await _deliver(events)

        assert [event["delta"] for event in events] == ["I think of a fig ", "the [MASKED]"]

    @pytest.mark.asyncio
    async def test_a_streamed_tool_call_next_to_reasoning_stays_on_the_released_envelope(self) -> None:
        function_call: Final = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup_fruit",
            "arguments": "",
        }
        events: Final = [
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "delta": "a persimmon",
            },
            {"type": "response.output_item.added", "output_index": 1, "item": function_call},
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '{"fruit":"fig"}',
            },
        ]

        await _deliver(events)

        assert events[0]["delta"] == "a [MASKED]"

    @pytest.mark.asyncio
    async def test_a_guardrail_that_reads_an_envelope_missing_the_answer_also_sees_the_answer(self) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=_envelope_missing_the_streamed_answer(), guardrail_to_apply=guardrail
        )

        assert guardrail.scanned_texts == ["I think of a fig", "I think of a figthe persimmon"]

    @pytest.mark.asyncio
    async def test_a_mask_on_an_answer_missing_from_the_envelope_fails_open(self) -> None:
        from litellm.proxy.policy_engine.pipeline_executor import UndeliverableStreamRewrite

        guardrail: Final = PersimmonTextMaskingGuardrail()

        with pytest.raises(UndeliverableStreamRewrite):
            await _deliver(_envelope_missing_the_streamed_answer(), guardrail)

        assert guardrail.scanned_texts == ["I think of a fig", "I think of a figthe persimmon"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("streamed_event", "envelope_item"),
        [
            (
                {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0, "delta": "a"},
                None,
            ),
            (
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "output_index": 1,
                    "delta": '{"fruit":"fig"}',
                },
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup_fruit",
                    "arguments": '{"fruit":"fig"}',
                },
            ),
            (
                {
                    "type": "response.output_text.delta",
                    "item_id": "msg_1",
                    "output_index": 2,
                    "content_index": 0,
                    "delta": "a",
                },
                _message_item("a"),
            ),
            (
                {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 2, "delta": "a"},
                {
                    "type": "compaction",
                    "id": "cmp_1",
                    "encrypted_content": json.dumps({"type": "compaction", "content": "a"}),
                },
            ),
        ],
        ids=["reasoning-only", "tool-call", "message", "compaction"],
    )
    async def test_an_envelope_that_holds_what_streamed_is_scanned_as_answer_and_reasoning_alone(
        self, streamed_event: dict, envelope_item: dict | None
    ) -> None:
        guardrail: Final = RecordingScanCountGuardrail()
        envelope_items: Final = () if envelope_item is None else (envelope_item,)

        await _deliver([streamed_event, _completed_event(_openai_reasoning_item("a fig"), *envelope_items)], guardrail)

        assert guardrail.scans == 1 + len(envelope_items)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "item",
        [_openai_reasoning_item("a fig"), _claude_reasoning_item("a fig")],
        ids=["openai", "claude"],
    )
    async def test_the_answer_is_the_first_text_a_guardrail_sees(self, item: dict) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await OpenAIResponsesHandler().process_output_response({"output": [item, _message_item()]}, guardrail)

        assert guardrail.scanned_texts[0] == "the fruit is a persimmon"
        assert "a fig" in guardrail.scanned_texts

    @pytest.mark.asyncio
    async def test_a_stream_envelope_also_puts_the_answer_first(self) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await _deliver(_openai_stream_events(), guardrail)

        assert guardrail.scanned_texts == ["the fruit is a persimmon", "I think of a persimmon"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail_class", [FirstTextOnlyGuardrail, LastTextOnlyGuardrail])
    async def test_a_guardrail_reading_one_end_of_the_texts_keeps_each_text_in_its_place(
        self, guardrail_class: type[PersimmonTextMaskingGuardrail]
    ) -> None:
        guardrail: Final = guardrail_class()
        response: Final = {"output": [_openai_reasoning_item("a persimmon"), _message_item()]}

        await OpenAIResponsesHandler().process_output_response(response, guardrail)

        assert guardrail.scanned_texts == ["the fruit is a persimmon", "a persimmon"]
        assert response["output"][1]["content"][0]["text"] == "the fruit is a [MASKED]"
        assert response["output"][0]["summary"][0]["text"] == "a [MASKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail_class", [FirstTextOnlyGuardrail, LastTextOnlyGuardrail])
    async def test_a_stream_with_a_guardrail_reading_one_end_keeps_each_text_in_its_place(
        self, guardrail_class: type[PersimmonTextMaskingGuardrail]
    ) -> None:
        events: Final = _openai_stream_events()

        await _deliver(events, guardrail_class())

        assert events[-1]["response"]["output"][1]["content"][0]["text"] == "the fruit is a [MASKED]"
        assert events[-1]["response"]["output"][0]["summary"][0]["text"] == "I think of a [MASKED]"
        assert events[4]["text"] == "I think of a [MASKED]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "item",
        [_openai_reasoning_item("a persimmon"), _claude_reasoning_item("a persimmon")],
        ids=["openai", "claude"],
    )
    async def test_the_answer_call_carries_only_the_answer(self, item: dict) -> None:
        guardrail: Final = CallRecordingGuardrail()

        await OpenAIResponsesHandler().process_output_response(
            {"model": "test-model", "output": [item, _message_item()]}, guardrail
        )

        assert guardrail.calls == [
            {"texts": ["the fruit is a persimmon"], "model": "test-model"},
            {"texts": ["a persimmon"], "model": "test-model"},
        ]

    @pytest.mark.asyncio
    async def test_a_tool_call_next_to_reasoning_reaches_a_guardrail_that_skips_tools_when_it_has_text(self) -> None:
        guardrail: Final = CallRecordingGuardrail()
        tool_call: Final = {"type": "function_call", "call_id": "call_1", "name": "look_up", "arguments": "{}"}

        await OpenAIResponsesHandler().process_output_response(
            {"output": [_openai_reasoning_item("a persimmon"), tool_call]}, guardrail
        )

        assert not guardrail.calls[0]["texts"]
        assert len(guardrail.calls[0]["tool_calls"]) == 1
        assert guardrail.calls[1] == {"texts": ["a persimmon"]}

    @pytest.mark.asyncio
    async def test_a_stream_scans_a_tool_call_apart_from_the_reasoning_next_to_it(self) -> None:
        guardrail: Final = CallRecordingGuardrail()
        tool_call: Final = {"type": "function_call", "call_id": "call_1", "name": "look_up", "arguments": "{}"}

        await _deliver([_completed_event(_openai_reasoning_item("a persimmon"), tool_call)], guardrail)

        assert not guardrail.calls[0]["texts"]
        assert len(guardrail.calls[0]["tool_calls"]) == 1
        assert guardrail.calls[1] == {"texts": ["a persimmon"], "model": "test-model"}

    @pytest.mark.asyncio
    async def test_distinct_reasoning_texts_share_one_call_by_default(self) -> None:
        guardrail: Final = CallRecordingGuardrail()

        await OpenAIResponsesHandler().process_output_response(
            {"output": [_openai_reasoning_item("a fig", "a plum"), _openai_reasoning_item("a fig")]}, guardrail
        )

        assert [call["texts"] for call in guardrail.calls] == [["a fig", "a plum"]]

    @pytest.mark.asyncio
    async def test_each_distinct_reasoning_text_gets_its_own_call_with_a_guardrail_that_reads_one_text(self) -> None:
        guardrail: Final = PerTextRecordingGuardrail()

        await OpenAIResponsesHandler().process_output_response(
            {"output": [_openai_reasoning_item("a fig", "a plum"), _openai_reasoning_item("a fig")]}, guardrail
        )

        assert [call["texts"] for call in guardrail.calls] == [["a fig"], ["a plum"]]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_returns_fewer_texts_than_it_got_still_masks_every_reasoning_text(self) -> None:
        response: Final = {"output": [_openai_reasoning_item("a fig", "a persimmon")]}

        await OpenAIResponsesHandler().process_output_response(response, FirstTextReturningGuardrail())

        assert [part["text"] for part in response["output"][0]["summary"]] == ["a fig", "a [MASKED]"]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_reads_only_the_last_text_still_masks_every_reasoning_text(self) -> None:
        response: Final = {"output": [_openai_reasoning_item("a persimmon", "a fig")]}

        await OpenAIResponsesHandler().process_output_response(response, LastTextScanningGuardrail())

        assert [part["text"] for part in response["output"][0]["summary"]] == ["a [MASKED]", "a fig"]

    @pytest.mark.asyncio
    async def test_the_content_filter_masks_every_reasoning_text_in_one_call(self) -> None:
        content_filter: Final = ContentFilterGuardrail(
            guardrail_name="mask-persimmon",
            blocked_words=[BlockedWord(keyword="persimmon", action=ContentFilterAction.MASK)],
        )
        response: Final = {
            "output": [_openai_reasoning_item("a persimmon", "two persimmon trees"), _message_item("a fig")]
        }
        request_data: Final[dict] = {"metadata": {}}

        await OpenAIResponsesHandler().process_output_response(response, content_filter, request_data=request_data)

        assert not any("persimmon" in part["text"] for part in response["output"][0]["summary"])
        assert len(request_data["metadata"]["standard_logging_guardrail_information"]) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail_class", [FirstTextOnlyGuardrail, LastTextOnlyGuardrail])
    async def test_a_guardrail_reading_one_end_of_many_reasoning_texts_masks_each_in_its_place(
        self, guardrail_class: type[PersimmonTextMaskingGuardrail]
    ) -> None:
        response: Final = {"output": [_openai_reasoning_item("a persimmon", "a fig and a persimmon")]}

        await OpenAIResponsesHandler().process_output_response(response, guardrail_class())

        assert [part["text"] for part in response["output"][0]["summary"]] == ["a [MASKED]", "a fig and a [MASKED]"]

    @pytest.mark.asyncio
    async def test_a_reasoning_text_equal_to_the_answer_is_masked_in_both_places(self) -> None:
        response: Final = {"output": [_openai_reasoning_item("the fruit is a persimmon"), _message_item()]}

        await OpenAIResponsesHandler().process_output_response(response, PersimmonTextMaskingGuardrail())

        assert response["output"][0]["summary"][0]["text"] == "the fruit is a [MASKED]"
        assert response["output"][1]["content"][0]["text"] == "the fruit is a [MASKED]"

    @pytest.mark.asyncio
    async def test_reasoning_is_scanned_after_the_answer_rewrite_reaches_the_response(self) -> None:
        guardrail: Final = ResponseSnapshotGuardrail()
        response: Final = {"output": [_openai_reasoning_item("a fig"), _message_item()]}

        await OpenAIResponsesHandler().process_output_response(response, guardrail, request_data={})

        assert "the fruit is a persimmon" in guardrail.response_snapshots[0]
        assert "the fruit is a [MASKED]" in guardrail.response_snapshots[1]

    @pytest.mark.asyncio
    async def test_a_stream_scans_reasoning_after_the_answer_rewrite_reaches_the_envelope(self) -> None:
        guardrail: Final = ResponseSnapshotGuardrail()

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[_completed_event(_openai_reasoning_item("a fig"), _message_item())],
            guardrail_to_apply=guardrail,
            request_data={},
        )

        assert "the fruit is a [MASKED]" in guardrail.response_snapshots[1]

    @pytest.mark.asyncio
    async def test_a_reasoning_only_response_hands_the_guardrail_the_caller_metadata(self) -> None:
        request_data: Final[dict] = {}

        await OpenAIResponsesHandler().process_output_response(
            {"output": [_openai_reasoning_item("a fig")]},
            CallRecordingGuardrail(),
            user_api_key_dict=UserAPIKeyAuth(key_alias="reader"),
            request_data=request_data,
        )

        assert request_data["litellm_metadata"]["user_api_key_key_alias"] == "reader"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("output", [{}, {"texts": []}, {"texts": None}], ids=["missing", "empty", "none"])
    async def test_a_guardrail_that_returns_no_text_leaves_the_reasoning_as_it_was(
        self, output: GenericGuardrailAPIInputs
    ) -> None:
        response: Final = {"output": [_openai_reasoning_item("a persimmon")]}

        await OpenAIResponsesHandler().process_output_response(response, FixedOutputGuardrail(output))

        assert response["output"][0]["summary"][0]["text"] == "a persimmon"

    @pytest.mark.asyncio
    async def test_a_reasoning_rewrite_stays_on_the_envelope_when_no_delivery_was_asked_for(self) -> None:
        events: Final = _openai_stream_events()

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=events, guardrail_to_apply=PersimmonTextMaskingGuardrail()
        )

        assert events[-1]["response"]["output"][0]["summary"][0]["text"] == "I think of a [MASKED]"
        assert events[4]["text"] == "I think of a persimmon"

    @pytest.mark.asyncio
    async def test_a_cached_replay_masks_every_event_that_repeats_the_response(self) -> None:
        response: Final = _response(_claude_reasoning_item(), _message_item())
        response.provider_specific_fields = _provider_fields("I think of a persimmon")
        events: Final = build_synthetic_response_events(transformed=response, logging_obj=None, chunk_size=8)
        assert "persimmon" in _sent(events)

        await _deliver(events)

        sent: Final = _sent(events)
        assert "persimmon" not in sent
        assert "[MASKED]" in sent

    @pytest.mark.asyncio
    async def test_a_cached_replay_keeps_the_signature_on_its_opening_events(self) -> None:
        response: Final = _response(_claude_reasoning_item(), _message_item())
        response.provider_specific_fields = _provider_fields("I think of a persimmon")
        events: Final = build_synthetic_response_events(transformed=response, logging_obj=None, chunk_size=8)

        await _deliver(events)

        expected_fields: Final = _provider_fields("I think of a [MASKED]")
        assert events[0].response.provider_specific_fields == expected_fields
        assert events[1].response.provider_specific_fields == expected_fields
        opened_blob: Final = decode_thinking_blocks(events[2].item.encrypted_content)
        assert opened_blob[0]["signature"] == "sig0"
        assert opened_blob[0]["thinking"] == "I think of a [MASKED]"

    @pytest.mark.asyncio
    async def test_a_response_status_event_without_provider_fields_is_left_alone(self) -> None:
        created: Final = {"type": "response.created", "response": {"id": "resp_1", "output": []}}
        completed: Final = _completed_event(_message_item("a fig"))
        completed["response"]["provider_specific_fields"] = _provider_fields("a persimmon")

        await _deliver([created, completed])

        assert created == {"type": "response.created", "response": {"id": "resp_1", "output": []}}

    @pytest.mark.asyncio
    async def test_a_blob_member_that_is_no_thinking_block_is_kept_and_never_scanned(self) -> None:
        stray_block: Final = {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ=", "thinking": "a stray persimmon"}
        blob: Final = json.dumps(
            [{"type": "thinking", "thinking": "a persimmon", "signature": "sig0"}, 7, stray_block],
            separators=(",", ":"),
        )
        item: Final = _claude_reasoning_item("a fig", blob)
        guardrail: Final = PersimmonTextMaskingGuardrail()

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, guardrail)

        assert guardrail.scanned_texts == ["a fig", "a persimmon"]
        assert json.loads(item["encrypted_content"]) == [
            {"type": "thinking", "thinking": "a [MASKED]", "signature": "sig0"},
            7,
            stray_block,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "empty_text"),
        [("summary", ""), ("summary", 7), ("summary", None), ("content", ""), ("content", None)],
    )
    async def test_a_reasoning_part_with_no_text_is_not_scanned(self, field: str, empty_text: object) -> None:
        guardrail: Final = RecordingScanCountGuardrail()
        item: Final = {"type": "reasoning", "id": "rs_1", field: [{"type": "summary_text", "text": empty_text}]}

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, guardrail)

        assert guardrail.scans == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("item", "part_text"),
        [
            (
                lambda: GenericResponseOutputItem.model_construct(
                    type="message",
                    id="msg_1",
                    status="completed",
                    role="assistant",
                    content=[{"type": "output_text", "text": "a persimmon", "annotations": []}],
                ),
                lambda item: item.content[0]["text"],
            ),
            (
                lambda: {
                    "type": "message",
                    "content": [OutputText(type="output_text", text="a persimmon", annotations=[])],
                },
                lambda item: item["content"][0].text,
            ),
        ],
        ids=["dict-part-on-a-model", "model-part-on-a-dict"],
    )
    async def test_an_answer_part_is_masked_however_it_is_held(
        self, item: Callable[[], object], part_text: Callable[[object], str]
    ) -> None:
        held_item: Final = item()

        await OpenAIResponsesHandler().process_output_response({"output": [held_item]}, PersimmonTextMaskingGuardrail())

        assert part_text(held_item) == "a [MASKED]"

    @pytest.mark.asyncio
    async def test_a_message_model_the_generic_shape_rejects_is_still_scanned(self) -> None:
        class MessageWithNoId(BaseModel):
            type: str = "message"
            content: list[OutputText]

        guardrail: Final = PersimmonTextMaskingGuardrail()
        item: Final = MessageWithNoId(content=[OutputText(type="output_text", text="a persimmon", annotations=[])])

        await OpenAIResponsesHandler().process_output_response({"output": [item]}, guardrail)

        assert guardrail.scanned_texts == ["a persimmon"]

    def test_two_items_at_one_index_both_reach_the_accumulated_string(self) -> None:
        position: Final = {"output_index": 0, "content_index": 0}
        events: Final = [
            {"type": "response.output_text.done", **position, "item_id": "msg_1", "text": "first "},
            {"type": "response.output_text.done", **position, "item_id": "msg_2", "text": "second"},
        ]

        assert OpenAIResponsesHandler().get_streaming_string_so_far(events) == "first second"

    def test_two_summary_parts_both_reach_the_accumulated_string(self) -> None:
        position: Final = {"item_id": "rs_1", "output_index": 0}
        events: Final = [
            {"type": "response.reasoning_summary_text.delta", **position, "summary_index": 0, "delta": "first "},
            {"type": "response.reasoning_summary_text.done", **position, "summary_index": 0, "text": "first "},
            {"type": "response.reasoning_summary_text.delta", **position, "summary_index": 1, "delta": "second"},
            {"type": "response.reasoning_summary_text.done", **position, "summary_index": 1, "text": "second"},
        ]

        assert OpenAIResponsesHandler().get_streaming_string_so_far(events) == "first second"

    def test_a_delta_with_no_summary_index_and_its_done_event_are_one_part(self) -> None:
        events: Final = _claude_stream_events()[1:3]

        assert OpenAIResponsesHandler().get_streaming_string_so_far(events) == "I think of a persimmon"

    @pytest.mark.parametrize(
        ("build_item", "changed"),
        [
            (_openai_reasoning_item, "a fig"),
            (lambda text: _claude_reasoning_item("same", _thinking_blob(text)), "a fig"),
        ],
        ids=["summary", "thinking-block"],
    )
    def test_a_changed_reasoning_text_changes_the_ended_stream_scan_key(
        self, build_item: Callable[[str], dict], changed: str
    ) -> None:
        def ended_key(text: str) -> object:
            return OpenAIResponsesHandler().get_streaming_scan_key(
                [{"type": "response.completed", "response": {"output": [build_item(text)]}}]
            )

        assert ended_key("a persimmon") != ended_key(changed)

    def test_a_changed_provider_field_thinking_text_changes_the_ended_stream_scan_key(self) -> None:
        def ended_key(thinking: str) -> object:
            completed = _completed_event(_message_item("the same answer"))
            completed["response"]["provider_specific_fields"] = _provider_fields(thinking)
            return OpenAIResponsesHandler().get_streaming_scan_key([completed])

        assert ended_key("a persimmon") != ended_key("a fig")

    def test_released_stream_carries_reasoning_a_mid_delta_cut_would_lose(self) -> None:
        events: Final = _cut_short_stream_events()

        released: Final = OpenAIResponsesHandler().released_stream_as_ended(events)

        assert list(released[:-1]) == events
        assert released[-1]["type"] == "response.incomplete"
        assert released[-1]["response"]["status"] == "incomplete"
        reasoning, message = released[-1]["response"]["output"]
        assert reasoning["summary"] == ({"type": "summary_text", "text": "I think of a persimmon"},)
        assert message == {
            "type": "message",
            "role": "assistant",
            "content": ({"type": "output_text", "text": "a persimmon"},),
        }

    @pytest.mark.asyncio
    async def test_a_refusal_released_next_to_reasoning_reaches_the_guardrail_after_the_stream_is_cut_short(
        self,
    ) -> None:
        guardrail: Final = PersimmonTextMaskingGuardrail()
        events: Final = [
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "summary_index": 0,
                "delta": "I think of a fig",
            },
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 1,
                "content_index": 0,
                "delta": "a clean answer",
            },
            {
                "type": "response.refusal.delta",
                "item_id": "msg_1",
                "output_index": 1,
                "content_index": 0,
                "delta": "the persimmon",
            },
        ]

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=list(OpenAIResponsesHandler().released_stream_as_ended(events)),
            guardrail_to_apply=guardrail,
        )

        assert any("the persimmon" in text for text in guardrail.scanned_texts)

    @pytest.mark.parametrize(
        "item",
        [_openai_reasoning_item("a persimmon"), _claude_reasoning_item("a persimmon")],
        ids=["openai", "claude"],
    )
    def test_released_stream_prefers_the_finished_item_fields(self, item: dict) -> None:
        events: Final = [{"type": "response.output_item.done", "output_index": 0, "item": item}]

        released: Final = OpenAIResponsesHandler().released_stream_as_ended(events)

        released_item: Final = released[-1]["response"]["output"][0]
        assert released_item["summary"] == item.get("summary")
        assert released_item["content"] == item["content"]
        assert released_item["encrypted_content"] == item["encrypted_content"]

    def test_released_stream_carries_reasoning_text_parts(self) -> None:
        events: Final = [
            {
                "type": "response.reasoning_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "a persimmon",
            },
        ]

        released: Final = OpenAIResponsesHandler().released_stream_as_ended(events)

        assert released[-1]["response"]["output"][0]["content"] == ({"type": "reasoning_text", "text": "a persimmon"},)

    def test_released_stream_without_reasoning_text_keeps_the_flat_envelope(self) -> None:
        events: Final = [
            {"type": "response.output_item.added", "output_index": 0, "item": {"id": "rs_1", "type": "reasoning"}},
            {"type": "response.output_text.delta", "output_index": 3, "content_index": 0, "delta": "hello"},
            {"type": "response.output_item.done", "output_index": 3, "item": _message_item("hello")},
        ]

        released: Final = OpenAIResponsesHandler().released_stream_as_ended(events)

        assert released[-1]["response"]["output"] == [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]}
        ]

    def test_released_stream_mid_delta_without_reasoning_stays_unenveloped(self) -> None:
        events: Final = [{"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "hi"}]

        assert OpenAIResponsesHandler().released_stream_as_ended(events) == tuple(events)


@pytest.mark.asyncio
async def test_output_guardrail_rewrite_reaches_the_text_of_an_openai_sdk_message_item() -> None:
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    response: Final = ResponsesAPIResponse(
        id="resp_123",
        created_at=1234567890,
        model="gpt-4",
        object="response",
        status="completed",
        output=[
            ResponseOutputMessage(
                type="message",
                id="msg_123",
                status="completed",
                role="assistant",
                content=[ResponseOutputText(type="output_text", text="My SSN is 123-45-6789", annotations=[])],
            )
        ],
    )

    await OpenAIResponsesHandler().process_output_response(
        response, TextsReplacingGuardrail(guardrail_name="masker", texts=("My SSN is [MASKED]",))
    )

    assert [part.text for part in response.output[0].content] == ["My SSN is [MASKED]"]


class _WordMaskingGuardrail(CustomGuardrail):
    def __init__(self, word: str) -> None:
        super().__init__(guardrail_name="word-masker")
        self.word = word
        self.seen_tool_call_arguments: list[str] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        messages: Final = inputs.get("structured_messages") or []
        tool_calls: Final = chain.from_iterable(message.get("tool_calls") or [] for message in messages)
        self.seen_tool_call_arguments.extend(tool_call["function"]["arguments"] for tool_call in tool_calls)
        return {**inputs, "structured_messages": json.loads(json.dumps(messages).replace(self.word, "[MASKED]"))}


_REPLAYED_CLAUDE_SEARCH_INPUT: Final = (
    {"role": "user", "content": "What is the weather in Paris?"},
    {
        "type": "tool_search_call",
        "id": "tsc_srvtoolu_01Search",
        "call_id": "srvtoolu_01Search",
        "execution": "server",
        "status": "completed",
        "arguments": {"pattern": "Paris weather"},
    },
    {
        "type": "tool_search_output",
        "id": "tso_srvtoolu_01Search",
        "call_id": "srvtoolu_01Search",
        "execution": "server",
        "status": "completed",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "defer_loading": True}],
    },
    {
        "type": "function_call",
        "call_id": "toolu_01GuardrailWeather",
        "name": "get_weather",
        "arguments": '{"city": "Paris"}',
    },
    {"type": "function_call_output", "call_id": "toolu_01GuardrailWeather", "output": "14C"},
    {"role": "user", "content": "Thanks"},
)


@pytest.mark.asyncio
async def test_a_guardrail_masks_the_arguments_of_a_replayed_claude_tool_search_and_keeps_the_search() -> None:
    guardrail: Final = _WordMaskingGuardrail("Paris")
    data: Final = {
        "model": "anthropic/claude-sonnet-5-5",
        "input": copy.deepcopy(list(_REPLAYED_CLAUDE_SEARCH_INPUT)),
        "tools": [{"type": "tool_search"}],
    }

    result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert guardrail.seen_tool_call_arguments == ['{"pattern": "Paris weather"}', '{"city": "Paris"}']
    assert result["input"][1:4] == [
        {**_REPLAYED_CLAUDE_SEARCH_INPUT[1], "arguments": {"pattern": "[MASKED] weather"}},
        _REPLAYED_CLAUDE_SEARCH_INPUT[2],
        {**_REPLAYED_CLAUDE_SEARCH_INPUT[3], "arguments": '{"city": "[MASKED]"}'},
    ]
    assert "Paris" not in json.dumps(result["input"])


@pytest.mark.asyncio
async def test_a_follow_up_without_a_search_tool_still_scans_the_claude_search_and_keeps_it_through_a_rewrite() -> None:
    guardrail: Final = _WordMaskingGuardrail("Paris")
    sent_input: Final = [{"role": "user", "content": "What is the weather?"}, *_REPLAYED_CLAUDE_SEARCH_INPUT[1:]]
    data: Final = {
        "model": "anthropic/claude-sonnet-5-5",
        "input": copy.deepcopy(sent_input),
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
    }

    result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

    assert guardrail.seen_tool_call_arguments == ['{"pattern": "Paris weather"}', '{"city": "Paris"}']
    assert result["input"][1:4] == [
        {**sent_input[1], "arguments": {"pattern": "[MASKED] weather"}},
        sent_input[2],
        {**sent_input[3], "arguments": '{"city": "[MASKED]"}'},
    ]


@pytest.mark.asyncio
async def test_a_guardrail_rewriting_another_turn_leaves_a_replayed_claude_tool_search_as_sent() -> None:
    data: Final = {
        "model": "anthropic/claude-sonnet-5-5",
        "input": copy.deepcopy(list(_REPLAYED_CLAUDE_SEARCH_INPUT)),
        "tools": [{"type": "tool_search"}],
    }

    result: Final = await OpenAIResponsesHandler().process_input_messages(data, _WordMaskingGuardrail("Thanks"))

    assert result["input"] == [*_REPLAYED_CLAUDE_SEARCH_INPUT[:5], {"role": "user", "content": "[MASKED]"}]


_REFUSAL: Final = "I can't share where Jane lives."
_MASKED_REFUSAL: Final = "I can't share where [NAME] lives."


class NameMaskingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.seen_texts: list[list[str]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = list(inputs.get("texts", []))
        self.seen_texts.append(texts)
        return {**inputs, "texts": [text.replace("Jane", "[NAME]") for text in texts]}


def _refused_message(*leading_text: str) -> GenericResponseOutputItem:
    return GenericResponseOutputItem(
        type="message",
        id="msg_123",
        status="incomplete",
        role="assistant",
        content=[
            *(OutputText(type="output_text", text=text, annotations=[]) for text in leading_text),
            ResponseOutputRefusal(type="refusal", refusal=_REFUSAL),
        ],
    )


def _refused_response(*leading_text: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_123",
        created_at=1234567890,
        model="claude-opus-5-5",
        object="response",
        status="incomplete",
        output=[_refused_message(*leading_text)],
    )


class TestRefusalPartsReachTextGuardrails:
    @pytest.mark.asyncio
    async def test_input_refusal_part_is_scanned_and_rewritten(self) -> None:
        guardrail: Final = NameMaskingGuardrail(guardrail_name="test")
        data: Final = {
            "model": "claude-opus-5-5",
            "input": [
                {"role": "user", "content": "Where does Jane live?"},
                {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": _REFUSAL}]},
            ],
        }

        result: Final = await OpenAIResponsesHandler().process_input_messages(data, guardrail)

        assert guardrail.seen_texts == [["Where does Jane live?", _REFUSAL]]
        assert result["input"][1]["content"] == [{"type": "refusal", "refusal": _MASKED_REFUSAL}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("leading_text", "expected_parts"),
        [
            ((), [("refusal", _MASKED_REFUSAL)]),
            (("Jane asked first.",), [("output_text", "[NAME] asked first."), ("refusal", _MASKED_REFUSAL)]),
        ],
        ids=["refusal_only", "text_then_refusal"],
    )
    async def test_output_refusal_part_is_scanned_and_rewritten(
        self, leading_text: tuple[str, ...], expected_parts: list[tuple[str, str]]
    ) -> None:
        guardrail: Final = NameMaskingGuardrail(guardrail_name="test")

        result: Final = await OpenAIResponsesHandler().process_output_response(
            _refused_response(*leading_text), guardrail
        )

        assert guardrail.seen_texts == [[*leading_text, _REFUSAL]]
        assert [
            (part["type"], part.get("text") or part.get("refusal"))
            for part in result.model_dump()["output"][0]["content"]
        ] == expected_parts

    @pytest.mark.asyncio
    async def test_output_refusal_part_in_an_openai_message_is_rewritten(self) -> None:
        guardrail: Final = NameMaskingGuardrail(guardrail_name="test")
        openai_message: Final = ResponseOutputMessage(
            type="message",
            id="msg_123",
            role="assistant",
            status="incomplete",
            content=[
                ResponseOutputText(type="output_text", text="Jane asked first.", annotations=[]),
                ResponseOutputRefusal(type="refusal", refusal=_REFUSAL),
            ],
        )

        result: Final = await OpenAIResponsesHandler().process_output_response(
            _refused_response().model_copy(update={"output": [openai_message]}), guardrail
        )

        assert guardrail.seen_texts == [["Jane asked first.", _REFUSAL]]
        assert [
            (part["type"], part.get("text") or part.get("refusal"))
            for part in result.model_dump()["output"][0]["content"]
        ] == [("output_text", "[NAME] asked first."), ("refusal", _MASKED_REFUSAL)]

    @pytest.mark.asyncio
    async def test_streamed_refusal_events_carry_the_rewrite(self) -> None:
        position: Final = {"item_id": "msg_123", "output_index": 0, "content_index": 0}
        events: Final = [
            RefusalDeltaEvent(type=ResponsesAPIStreamEvents.REFUSAL_DELTA, delta=_REFUSAL, **position),
            RefusalDoneEvent(type=ResponsesAPIStreamEvents.REFUSAL_DONE, refusal=_REFUSAL, **position),
            ContentPartDoneEvent(
                type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
                part=ContentPartDonePartRefusal(type="refusal", refusal=_REFUSAL),
                **position,
            ),
            OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, output_index=0, item=_refused_message()
            ),
            ResponseIncompleteEvent(type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE, response=_refused_response()),
        ]

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=NameMaskingGuardrail(guardrail_name="test"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert [json.loads(event.model_dump_json()) for event in events] == [
            json.loads(event.model_dump_json())
            for event in (
                RefusalDeltaEvent(type=ResponsesAPIStreamEvents.REFUSAL_DELTA, delta=_MASKED_REFUSAL, **position),
                RefusalDoneEvent(type=ResponsesAPIStreamEvents.REFUSAL_DONE, refusal=_MASKED_REFUSAL, **position),
                ContentPartDoneEvent(
                    type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
                    part=ContentPartDonePartRefusal(type="refusal", refusal=_MASKED_REFUSAL),
                    **position,
                ),
                OutputItemDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                    output_index=0,
                    item=_refused_message().model_copy(
                        update={"content": [ResponseOutputRefusal(type="refusal", refusal=_MASKED_REFUSAL)]}
                    ),
                ),
                ResponseIncompleteEvent(
                    type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
                    response=_refused_response().model_copy(
                        update={
                            "output": [
                                _refused_message().model_copy(
                                    update={"content": [ResponseOutputRefusal(type="refusal", refusal=_MASKED_REFUSAL)]}
                                )
                            ]
                        }
                    ),
                ),
            )
        ]

    @pytest.mark.asyncio
    async def test_cut_refusal_stream_carries_the_rewrite(self) -> None:
        position: Final = {"item_id": "msg_123", "output_index": 0, "content_index": 0}
        events: Final = [
            RefusalDeltaEvent(type=ResponsesAPIStreamEvents.REFUSAL_DELTA, delta=_REFUSAL, **position),
            RefusalDoneEvent(type=ResponsesAPIStreamEvents.REFUSAL_DONE, refusal=_REFUSAL, **position),
        ]

        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=events,
            guardrail_to_apply=NameMaskingGuardrail(guardrail_name="test"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert (events[0].delta, events[1].refusal) == (_MASKED_REFUSAL, _MASKED_REFUSAL)


def test_a_refusal_done_event_alone_supplies_the_text_to_scan() -> None:
    refusal: Final = "I cannot help alice@example.com"
    done_event: Final = {"type": "response.refusal.done", "output_index": 0, "content_index": 0, "refusal": refusal}

    assert OpenAIResponsesHandler().get_streaming_string_so_far([done_event]) == refusal
