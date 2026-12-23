

from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import pytest

import litellm
from litellm.integrations.lunary import LunaryLogger, parse_messages, parse_tool_calls
from litellm.types.utils import (
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Function,
)


def test_parse_tool_calls_serializes_custom_tool_calls():
    custom_call = ChatCompletionMessageCustomToolCall(
        id="call_c",
        custom={"name": "ApplyPatch", "input": "*** Begin Patch"},
    )
    function_call = ChatCompletionMessageToolCall(
        id="call_f",
        type="function",
        function=Function(name="read_file", arguments='{"path": "a.py"}'),
    )
    parsed = parse_tool_calls([custom_call, function_call])
    assert parsed == [
        {
            "type": "custom",
            "id": "call_c",
            "function": {"name": "ApplyPatch", "arguments": "*** Begin Patch"},
        },
        {
            "type": "function",
            "id": "call_f",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
        },
    ]


def test_parse_tool_calls_none_passthrough():
    assert parse_tool_calls(None) is None


def test_parse_messages_lists_server_tool_calls_before_client_calls():
    response: Final = litellm.ModelResponse(
        choices=[
            litellm.Choices(
                index=0,
                finish_reason="tool_calls",
                message=litellm.Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                        }
                    ],
                    provider_specific_fields={
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "persimmon"}'},
                            }
                        ]
                    },
                ),
            )
        ],
    )
    assert parse_messages(response.choices) == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "type": "function",
                "id": "srvtoolu_01",
                "function": {"name": "web_search", "arguments": '{"query": "persimmon"}'},
            },
            {"type": "function", "id": "call_1", "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}},
        ],
    }


@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize("event", ["end", "error"])
def test_lunary_input_drops_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, event: str
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    question: Final = {"type": "text", "text": "What is in this scan?"}
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    track_event: Final = MagicMock()
    logger: Final = LunaryLogger.__new__(LunaryLogger)
    monkeypatch.setattr(logger, "lunary_client", SimpleNamespace(track_event=track_event), raising=False)

    logger.log_event(
        kwargs={},
        type="llm",
        event=event,
        run_id="run_1",
        model="gpt-4o",
        print_verbose=lambda _: None,
        input=[{"role": "user", "content": [image, question]}],
    )

    start: Final = track_event.call_args_list[0]
    assert start.kwargs["input"] == {"role": "user", "content": [question] if strip else [image, question]}
