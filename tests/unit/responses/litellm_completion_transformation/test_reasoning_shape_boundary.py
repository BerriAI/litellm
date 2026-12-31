from typing import Final, Literal

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.types.utils import GenericGuardrailAPIInputs, ModelResponse

_TOOL_CALL: Final = {
    "id": "call_example",
    "type": "function",
    "function": {"name": "record_text", "arguments": '{"content":"hello"}'},
}
_CUSTOM_TOOL: Final = {"type": "custom", "name": "record_text", "format": {"type": "text"}}
_FUNCTION_TOOL: Final = {"type": "function", "name": "record_text", "parameters": {"type": "object"}}


def _output(message: dict[str, object], tools: list[dict[str, object]]) -> list[dict[str, object]]:
    source: Final = ModelResponse(
        model="example",
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
    )
    response: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="example", chat_completion_response=source, responses_api_request={"tools": tools}
    )
    return response.model_dump()["output"]


@pytest.mark.parametrize(
    ("message", "tools", "answer_type"),
    [
        ({"content": None, "tool_calls": [_TOOL_CALL]}, [_CUSTOM_TOOL], "custom_tool_call"),
        ({"content": None, "tool_calls": [_TOOL_CALL]}, [_FUNCTION_TOOL], "function_call"),
        ({"content": "hello"}, [], "message"),
    ],
    ids=["custom tool", "function tool", "plain text"],
)
def test_reasoning_item_carries_its_text_in_summary(
    message: dict[str, object], tools: list[dict[str, object]], answer_type: str
) -> None:
    reasoning, answer = _output({**message, "reasoning_content": "plan"}, tools)

    assert reasoning["type"] == "reasoning"
    assert reasoning["summary"] == [{"type": "summary_text", "text": "plan"}]
    assert [part["text"] for part in reasoning["content"]] == ["plan"]
    assert answer["type"] == answer_type


def test_summary_follows_each_written_reasoning_segment() -> None:
    items: Final = _output(
        {
            "content": "ab",
            "reasoning_content": "firstsecond",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "first", "signature": "sig1"},
                {"type": "thinking", "thinking": "second", "signature": "sig2", "text_offset": 1},
            ],
            "tool_calls": [_TOOL_CALL],
        },
        [_CUSTOM_TOOL],
    )

    assert [item["type"] for item in items] == ["reasoning", "message", "reasoning", "message", "custom_tool_call"]
    assert [item["summary"] for item in items if item["type"] == "reasoning"] == [
        [{"type": "summary_text", "text": text}] for text in ("first", "second")
    ]


def test_replayed_reasoning_item_does_not_repeat_its_text() -> None:
    reasoning: Final = _output({"content": "hello", "reasoning_content": "plan"}, [])[0]

    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[{"role": "user", "content": "hi"}, reasoning, {"role": "assistant", "content": "hello"}],
        responses_api_request={},
    )

    assert str(messages).count("plan") <= 1


class _PlanMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.replace("plan", "[MASKED]") for text in inputs.get("texts") or []]}


@pytest.mark.asyncio
async def test_output_guardrail_masks_the_summary_as_well_as_the_content() -> None:
    source: Final = ModelResponse(
        model="example",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello", "reasoning_content": "plan"},
            }
        ],
    )
    response: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="example", chat_completion_response=source, responses_api_request={}
    )

    masked: Final = await OpenAIResponsesHandler().process_output_response(
        response=response, guardrail_to_apply=_PlanMaskingGuardrail(guardrail_name="mask")
    )

    reasoning: Final = masked.model_dump()["output"][0]
    assert reasoning["summary"] == [{"type": "summary_text", "text": "[MASKED]"}]
    assert [part["text"] for part in reasoning["content"]] == ["[MASKED]"]
