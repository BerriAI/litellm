import traceback
from collections.abc import Callable
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.litellm_core_utils.initialize_dynamic_callback_params import validate_excluded_services_value
from litellm.types.utils import (
    CAPTURE_MESSAGE_CONTENT_VALUES,
    CallTypes,
    CaptureMessageContent,
    EmbeddingResponse,
    ImageResponse,
    Message,
    ModelResponse,
    ModelResponseStream,
    TextCompletionResponse,
    TokenCountResponse,
    Usage,
    captures_span_content,
)


@pytest.mark.parametrize("value", ["", "  ", "auth", "none,redis", "redis,", ",postgres"])
def test_invalid_excluded_services_values_are_rejected(value: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid excluded_services.*none"):
        validate_excluded_services_value(value)


@pytest.mark.parametrize(
    "mode",
    [
        CaptureMessageContent.NO_CONTENT,
        CaptureMessageContent.SPAN_ONLY,
        CaptureMessageContent.EVENT_ONLY,
        CaptureMessageContent.SPAN_AND_EVENT,
    ],
)
def test_capture_message_content_members_are_plain_strings(mode: str) -> None:
    assert type(mode) is str
    assert (str(mode), f"{mode}", repr(mode)) == (mode, mode, repr(str(mode)))


def test_a_destination_may_only_set_the_span_capture_modes() -> None:
    assert CAPTURE_MESSAGE_CONTENT_VALUES == {"no_content", "span_only"}


def test_capture_message_content_constructor_accepts_any_string() -> None:
    assert CaptureMessageContent("custom") == "custom"


@pytest.mark.parametrize(
    ("mode", "captures"),
    [
        ("no_content", False),
        ("span_only", True),
        ("event_only", False),
        ("span_and_event", True),
        ("bogus", False),
        (None, False),
    ],
)
def test_captures_span_content(mode: str | None, captures: bool) -> None:
    assert captures_span_content(mode) is captures


@pytest.mark.parametrize("call_type", ["compact_responses", "acompact_responses"])
def test_responses_compact_call_types_round_trip_their_public_names(call_type: str) -> None:
    assert CallTypes(call_type).value == call_type


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"
_NOT_A_STRING: Final = {"text": _REPLY_TEXT}


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda: ModelResponse(
                choices=[{"index": 0, "finish_reason": "stop", "message": {"content": _NOT_A_STRING}}]
            ),
            id="chat-message-content",
        ),
        pytest.param(
            lambda: Message(
                content="ok",
                tool_calls=[
                    {"id": "call_1", "type": "function", "function": {"name": _NOT_A_STRING, "arguments": "{}"}}
                ],
            ),
            id="chat-tool-call-name",
        ),
        pytest.param(
            lambda: ModelResponseStream(
                choices=[
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_1", "function": {"name": _NOT_A_STRING, "arguments": ""}}
                            ]
                        },
                    }
                ]
            ),
            id="stream-tool-call-name",
        ),
        pytest.param(
            lambda: Usage(prompt_tokens=1, completion_tokens=1, prompt_tokens_details={"cached_tokens": _REPLY_TEXT}),
            id="usage-details",
        ),
        pytest.param(lambda: EmbeddingResponse(model=_NOT_A_STRING, data=[]), id="embedding-model"),
        pytest.param(lambda: ImageResponse(data=[{"url": _NOT_A_STRING}]), id="image-url"),
        pytest.param(lambda: TextCompletionResponse(id=_NOT_A_STRING), id="text-completion-id"),
        pytest.param(
            lambda: TokenCountResponse(
                total_tokens=_REPLY_TEXT, request_model="m", model_used="m", tokenizer_type="provider"
            ),
            id="token-count",
        ),
    ],
)
def test_a_reply_that_fails_to_build_a_response_object_stays_out_of_the_error(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError) as raised:
        build()

    assert raised.value.error_count() >= 1
    assert _REPLY_TEXT not in str(raised.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))
