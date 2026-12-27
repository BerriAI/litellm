from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.types.utils import ModelResponse


def test_reasoning_shape_boundary() -> None:
    call = {
        "id": "call_example",
        "type": "function",
        "function": {"name": "record_text", "arguments": '{"content":"hello"}'},
    }
    message = {"role": "assistant", "content": None, "reasoning_content": "plan", "tool_calls": [call]}
    source = ModelResponse(model="example", choices=[{"index": 0, "finish_reason": "tool_calls", "message": message}])
    request = {
        "tools": [{"type": "custom", "name": "record_text", "description": "Record text", "format": {"type": "text"}}]
    }
    response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="example", chat_completion_response=source, responses_api_request=request
    )
    items = response.model_dump()["output"]
    assert items[0]["summary"] == [{"type": "summary_text", "text": "plan"}]
    assert items[1]["type"] == "custom_tool_call"
    assert items[1]["input"] == "hello"


def test_custom_tool_in_another_choice_does_not_change_reasoning() -> None:
    call = {"id": "call_other", "type": "function", "function": {"name": "record_text", "arguments": "{}"}}
    source = ModelResponse(
        model="example",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok", "reasoning_content": "plan"},
            },
            {"index": 1, "finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}},
        ],
    )
    response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="example",
        chat_completion_response=source,
        responses_api_request={"tools": [{"type": "custom", "name": "record_text", "format": {"type": "text"}}]},
    )
    reasoning, message, tool = response.model_dump()["output"]
    assert (reasoning["type"], message["type"], tool["type"]) == ("reasoning", "message", "custom_tool_call")
    assert not reasoning.get("summary")


def test_reused_call_id_does_not_link_reasoning_across_choices() -> None:
    source = ModelResponse(
        model="example",
        choices=[
            {
                "index": i,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "plan",
                    "tool_calls": [{"id": "same", "type": "function", "function": {"name": name, "arguments": "{}"}}],
                },
            }
            for i, name in enumerate(("lookup", "record_text"))
        ],
    )
    result = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="example",
        chat_completion_response=source,
        responses_api_request={"tools": [{"type": "custom", "name": "record_text", "format": {"type": "text"}}]},
    )
    reasoning, regular, custom = result.model_dump()["output"]
    assert (regular["type"], custom["type"]) == ("function_call", "custom_tool_call")
    assert not reasoning.get("summary")


def test_summary_follows_each_written_reasoning_segment() -> None:
    message = {
        "role": "assistant",
        "content": "ab",
        "reasoning_content": "firstsecond",
        "thinking_blocks": [
            {"type": "thinking", "thinking": "first", "signature": "sig1"},
            {"type": "thinking", "thinking": "second", "signature": "sig2", "text_offset": 1},
        ],
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "record_text", "arguments": "{}"}}],
    }
    source = ModelResponse(model="example", choices=[{"index": 0, "finish_reason": "tool_calls", "message": message}])
    result = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="example",
        chat_completion_response=source,
        responses_api_request={"tools": [{"type": "custom", "name": "record_text", "format": {"type": "text"}}]},
    )
    items = result.model_dump()["output"]
    assert [item["type"] for item in items] == ["reasoning", "message", "reasoning", "message", "custom_tool_call"]
    assert [item["summary"] for item in items if item["type"] == "reasoning"] == [
        [{"type": "summary_text", "text": text}] for text in ("first", "second")
    ]
