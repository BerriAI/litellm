from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Final

import pytest
from openai.types.responses import ResponseFunctionToolCall, ResponseReasoningItem
from openai.types.responses.response_reasoning_item import Summary

from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.litellm_core_utils.agentic_loop_refusal import finalize_refused_responses_turn
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import ModelResponse

_REFUSED_CALL: Final = {"tool_calls": [{"call_id": "call_1", "name": "retrieve"}]}
_LOGGING: Final = SimpleNamespace(model_call_details={}, bridged_chat_request=None)


def _reasoning_item() -> ResponseReasoningItem:
    return ResponseReasoningItem(
        id="rs_1",
        type="reasoning",
        summary=[Summary(type="summary_text", text="Need the document.")],
    )


def _function_call(call_id: str, name: str) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(type="function_call", call_id=call_id, name=name, arguments="{}")


def _message_item(text: str) -> Mapping[str, object]:
    return {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _web_search_call() -> Mapping[str, object]:
    return {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search"}}


def _file_search_call() -> Mapping[str, object]:
    return {"type": "file_search_call", "id": "fs_1", "status": "completed", "queries": ["doc"]}


def _responses_turn(output: Sequence[object]) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model="gpt-x",
        object="response",
        status="completed",
        output=list(output),
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )


def _chat_from_finalized(response: ResponsesAPIResponse) -> ModelResponse:
    return LiteLLMResponsesTransformationHandler().transform_response(
        model="gpt-x",
        raw_response=response,
        model_response=ModelResponse(),
        logging_obj=_LOGGING,
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={"custom_llm_provider": "openai"},
        encoding=None,
    )


def _item_types(items: Sequence[object]) -> tuple[object, ...]:
    return tuple(message_field(item, "type") for item in items)


def test_refused_reasoning_and_function_call_transforms_to_a_stopped_empty_assistant_turn() -> None:
    response: Final = _responses_turn((_reasoning_item(), _function_call("call_1", "retrieve")))

    finalized: Final = BaseLLMHTTPHandler._finalize_refused_agentic_response(
        response=response, tool_calls=_REFUSED_CALL
    )
    chat: Final = _chat_from_finalized(finalized)

    assert chat.choices[0].finish_reason == "stop"
    assert chat.choices[0].message.content == ""
    assert chat.choices[0].message.tool_calls is None
    assert [item["id"] for item in chat.choices[0].message.reasoning_items] == ["rs_1"]


def test_refused_function_call_alone_transforms_to_a_stopped_empty_assistant_turn() -> None:
    response: Final = _responses_turn((_function_call("call_1", "retrieve"),))

    finalized: Final = finalize_refused_responses_turn(response, _REFUSED_CALL)
    chat: Final = _chat_from_finalized(finalized)

    assert chat.choices[0].finish_reason == "stop"
    assert chat.choices[0].message.content == ""
    assert chat.choices[0].message.tool_calls is None


def test_refused_reasoning_web_search_and_function_call_transforms_to_a_stopped_empty_assistant_turn() -> None:
    response: Final = _responses_turn((_reasoning_item(), _web_search_call(), _function_call("call_1", "retrieve")))

    finalized: Final = finalize_refused_responses_turn(response, _REFUSED_CALL)
    chat: Final = _chat_from_finalized(finalized)

    assert chat.choices[0].finish_reason == "stop"
    assert chat.choices[0].message.content == ""
    assert chat.choices[0].message.tool_calls is None
    assert [item["id"] for item in chat.choices[0].message.reasoning_items] == ["rs_1"]


def test_refused_file_search_and_function_call_transforms_to_a_stopped_empty_assistant_turn() -> None:
    response: Final = _responses_turn((_file_search_call(), _function_call("call_1", "retrieve")))

    finalized: Final = finalize_refused_responses_turn(response, _REFUSED_CALL)
    chat: Final = _chat_from_finalized(finalized)

    assert chat.choices[0].finish_reason == "stop"
    assert chat.choices[0].message.content == ""
    assert chat.choices[0].message.tool_calls is None


def test_refused_dict_output_items_still_transform_to_a_stopped_turn() -> None:
    response: Final = _responses_turn(
        (
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "retrieve", "arguments": "{}"},
        )
    )

    finalized: Final = finalize_refused_responses_turn(response, _REFUSED_CALL)
    chat: Final = _chat_from_finalized(finalized)

    assert chat.choices[0].finish_reason == "stop"
    assert chat.choices[0].message.content == ""
    assert [item["id"] for item in chat.choices[0].message.reasoning_items] == ["rs_1"]


@pytest.mark.parametrize(
    "surviving",
    [
        (_function_call("call_client", "lookup"),),
        (_message_item("Looking that up."),),
    ],
    ids=["surviving_function_call", "surviving_message"],
)
def test_surviving_output_keeps_the_turn_without_an_extra_empty_message(surviving: Sequence[object]) -> None:
    response: Final = _responses_turn((*surviving, _function_call("call_1", "retrieve")))

    finalized: Final = finalize_refused_responses_turn(response, _REFUSED_CALL)

    assert _item_types(finalized.output) == _item_types(surviving)


def test_a_turn_with_no_refused_calls_keeps_its_output() -> None:
    original: Final = (_reasoning_item(), _function_call("call_client", "lookup"))
    response: Final = _responses_turn(original)

    finalized: Final = finalize_refused_responses_turn(
        response, {"tool_calls": [{"call_id": "call_other", "name": "other"}]}
    )

    assert tuple(finalized.output) == tuple(response.output)
