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
