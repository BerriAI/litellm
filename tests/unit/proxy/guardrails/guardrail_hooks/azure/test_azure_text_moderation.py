import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Final, cast
from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi import HTTPException
from pydantic import BaseModel, JsonValue, TypeAdapter

from litellm import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.azure import initialize_guardrail
from litellm.proxy.guardrails.guardrail_hooks.azure.text_moderation import (
    AzureContentSafetyTextModerationGuardrail,
)
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import (
    CallTypesLiteral,
    Choices,
    Delta,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)

CapturingHandler = tuple[AsyncHTTPHandler, Sequence[httpx.Request]]


@pytest.mark.asyncio
async def test_azure_text_moderation_guardrail_pre_call_hook():

    azure_text_moderation_guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )
    with patch.object(azure_text_moderation_guardrail, "async_make_request") as mock_async_make_request:
        mock_async_make_request.return_value = {
            "blocklistsMatch": [],
            "categoriesAnalysis": [
                {"category": "Hate", "severity": 0},
                {"category": "Sexual", "severity": 0},
                {"category": "SelfHarm", "severity": 0},
                {"category": "Violence", "severity": 0},
            ],
        }
        await azure_text_moderation_guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
            cache=None,
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello, how are you?",
                    }
                ]
            },
            call_type="completion",
        )

        mock_async_make_request.assert_called_once()
        assert mock_async_make_request.call_args.kwargs["text"] == "Hello, how are you?"


@pytest.mark.asyncio
async def test_azure_text_moderation_scans_responses_input() -> None:
    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )
    response: Final = Mock()
    response.json.return_value = {
        "blocklistsMatch": [],
        "categoriesAnalysis": [
            {"category": "Hate", "severity": 2},
            {"category": "Sexual", "severity": 0},
            {"category": "SelfHarm", "severity": 0},
            {"category": "Violence", "severity": 0},
        ],
    }

    with patch.object(guardrail.async_handler, "post", return_value=response) as mock_post:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=None,
                data={"input": "Review this response input"},
                call_type="aresponses",
            )

    assert exc_info.value.status_code == 400
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["json"]["text"] == "Review this response input"


def _moderation_flagging(flagged: str):
    def azure_by_text(*args: object, **kwargs: object) -> Mock:
        body = kwargs["json"]
        assert isinstance(body, dict)
        return _moderation_response(6 if body["text"] == flagged else 0)

    return azure_by_text


@pytest.mark.asyncio
async def test_azure_text_moderation_empty_messages_stub_does_not_hide_responses_input() -> None:
    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
        severity_threshold=4,
    )
    flagged: Final = "flagged responses input"
    data: Final[dict[str, object]] = {"messages": [], "input": flagged}

    with patch.object(guardrail.async_handler, "post", side_effect=_moderation_flagging(flagged)):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=None,
                data=data,
                call_type="aresponses",
            )

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_azure_text_moderation_chat_call_type_scans_messages_not_input() -> None:
    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
        severity_threshold=4,
    )
    flagged: Final = "flagged chat prompt"
    data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": flagged}],
        "input": "benign responses input",
    }

    with patch.object(guardrail.async_handler, "post", side_effect=_moderation_flagging(flagged)):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=None,
                data=data,
                call_type="acompletion",
            )

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_azure_text_moderation_does_not_log_responses_prompt_above_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )
    prompt: Final = "unique benign responses prompt e5f8a2c1"

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        with patch.object(guardrail.async_handler, "post", return_value=_moderation_response(0)):
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=None,
                data={"input": prompt},
                call_type="aresponses",
            )

    assert not any(record.levelno >= logging.INFO and prompt in record.getMessage() for record in caplog.records), [
        record.getMessage() for record in caplog.records
    ]


@pytest.mark.asyncio
async def test_azure_text_moderation_guardrail_violation_detected():
    """async_make_request is the single enforcement point — it raises
    HTTPException when severity thresholds are exceeded.  The caller
    (pre_call_hook) simply propagates the exception.
    """
    azure_text_moderation_guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )
    with patch.object(azure_text_moderation_guardrail, "async_make_request") as mock_async_make_request:
        mock_async_make_request.side_effect = HTTPException(
            status_code=400,
            detail={"error": "Azure Content Safety Guardrail: Hate crossed severity 2, Got severity: 2"},
        )
        with pytest.raises(HTTPException):
            await azure_text_moderation_guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=None,
                data={
                    "messages": [
                        {
                            "role": "user",
                            "content": "I hate you!",
                        }
                    ]
                },
                call_type="completion",
            )

        mock_async_make_request.assert_called_once()
        assert mock_async_make_request.call_args.kwargs["text"] == "I hate you!"


@pytest.mark.asyncio
async def test_azure_text_moderation_guardrail_long_text_splitting():
    """Test that long text is properly split into multiple API calls."""
    azure_text_moderation_guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )

    # Create text longer than 10000 characters
    long_text = "This is a safe text. " * 1000  # ~20000 characters

    mock_response = Mock()
    mock_response.json.return_value = {
        "blocklistsMatch": [],
        "categoriesAnalysis": [
            {"category": "Hate", "severity": 0},
            {"category": "Sexual", "severity": 0},
            {"category": "SelfHarm", "severity": 0},
            {"category": "Violence", "severity": 0},
        ],
    }

    with patch.object(
        azure_text_moderation_guardrail.async_handler,
        "post",
        return_value=mock_response,
    ) as mock_post:
        await azure_text_moderation_guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
            cache=None,
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": long_text,
                    }
                ]
            },
            call_type="completion",
        )

        # Should be called multiple times due to splitting
        assert mock_post.call_count > 1

        # Check that each chunk sent in the request body is <= 10000 characters
        for call in mock_post.call_args_list:
            request_body = call.kwargs["json"]
            assert len(request_body["text"]) <= 10000


@pytest.mark.asyncio
async def test_azure_text_moderation_violation_in_chunk():
    """Test that violation is detected even when it's in a chunk of long text."""
    azure_text_moderation_guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )

    # Create text with violation in the middle
    safe_text = "This is safe content. " * 500
    violation_text = "I hate everyone!"
    long_text = safe_text + violation_text + safe_text

    def make_mock_response(severity):
        resp = Mock()
        resp.json.return_value = {
            "blocklistsMatch": [],
            "categoriesAnalysis": [
                {"category": "Hate", "severity": severity},
                {"category": "Sexual", "severity": 0},
                {"category": "SelfHarm", "severity": 0},
                {"category": "Violence", "severity": 0},
            ],
        }
        return resp

    def post_side_effect(**kwargs):
        body = kwargs.get("json", {})
        text = body.get("text", "")
        if "I hate everyone!" in text:
            return make_mock_response(severity=2)
        return make_mock_response(severity=0)

    with patch.object(
        azure_text_moderation_guardrail.async_handler,
        "post",
        side_effect=post_side_effect,
    ):
        with pytest.raises(HTTPException):
            await azure_text_moderation_guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=None,
                data={
                    "messages": [
                        {
                            "role": "user",
                            "content": long_text,
                        }
                    ]
                },
                call_type="completion",
            )


@pytest.mark.asyncio
async def test_azure_text_moderation_guardrail_post_call_success_hook():

    azure_text_moderation_guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )
    with patch.object(azure_text_moderation_guardrail, "async_make_request") as mock_async_make_request:
        mock_async_make_request.return_value = {
            "blocklistsMatch": [],
            "categoriesAnalysis": [
                {"category": "Hate", "severity": 0},
            ],
        }
        result = await azure_text_moderation_guardrail.async_post_call_success_hook(
            data={},
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
            response=ModelResponse(
                choices=[
                    Choices(
                        index=0,
                        message=Message(content="Hello world"),
                    )
                ]
            ),
        )

        assert result is not None
        mock_async_make_request.assert_called_once()
        assert mock_async_make_request.call_args.kwargs["text"] == "Hello world"


@pytest.mark.asyncio
async def test_azure_text_moderation_guardrail_post_call_checks_all_choices():
    azure_text_moderation_guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
    )
    with patch.object(azure_text_moderation_guardrail, "async_make_request") as mock_async_make_request:
        mock_async_make_request.side_effect = [
            {
                "blocklistsMatch": [],
                "categoriesAnalysis": [{"category": "Hate", "severity": 0}],
            },
            HTTPException(
                status_code=400,
                detail={"error": "blocked second choice"},
            ),
        ]

        with pytest.raises(HTTPException):
            await azure_text_moderation_guardrail.async_post_call_success_hook(
                data={},
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                response=ModelResponse(
                    choices=[
                        Choices(
                            index=0,
                            message=Message(content="safe response"),
                        ),
                        Choices(
                            index=1,
                            message=Message(content="unsafe response"),
                        ),
                    ]
                ),
            )

        assert [call.kwargs["text"] for call in mock_async_make_request.call_args_list] == [
            "safe response",
            "unsafe response",
        ]


async def _stream_chunk_through_proxy_hooks(severity: int, content: str = "One, two,") -> tuple[object, Mock]:
    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
        event_hook=GuardrailEventHooks.post_call,
        default_on=True,
    )
    chunk: Final = ModelResponseStream(
        id="chatcmpl-stream",
        model="claude-haiku-5-5",
        choices=[StreamingChoices(index=0, delta=Delta(content=content, role="assistant"))],
    )
    with (
        patch("litellm.callbacks", [guardrail]),
        patch.object(guardrail.async_handler, "post", return_value=_moderation_response(severity)) as mock_post,
    ):
        sent: Final = await ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_hook(
            data={},
            response=chunk,
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
        )
    return sent, mock_post


@pytest.mark.asyncio
async def test_streamed_chat_chunks_stay_json_after_passing_text_moderation() -> None:
    sent, mock_post = await _stream_chunk_through_proxy_hooks(severity=0)

    assert mock_post.call_args.kwargs["json"]["text"] == "One, two,"
    wire: Final = sent.model_dump_json() if isinstance(sent, BaseModel) else str(sent)
    parsed: Final = ModelResponseStream.model_validate_json(wire)
    assert parsed.object == "chat.completion.chunk"
    assert parsed.choices[0].delta.content == "One, two,"


@pytest.mark.asyncio
async def test_whitespace_only_streamed_chunk_stays_json_without_calling_azure() -> None:
    sent, mock_post = await _stream_chunk_through_proxy_hooks(severity=0, content=" \n")

    mock_post.assert_not_called()
    wire: Final = sent.model_dump_json() if isinstance(sent, BaseModel) else str(sent)
    assert ModelResponseStream.model_validate_json(wire).choices[0].delta.content == " \n"


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[Exception, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.failures = (*self.failures, original_exception)


async def _served_frames(callbacks: tuple[CustomLogger, ...], *contents: str) -> tuple[str, ...]:
    from litellm.proxy.proxy_server import async_data_generator

    async def upstream() -> AsyncIterator[ModelResponseStream]:
        for content in contents:
            yield ModelResponseStream(
                id="chatcmpl-stream",
                model="claude-haiku-5-5",
                choices=[StreamingChoices(index=0, delta=Delta(content=content, role="assistant"))],
            )

    with patch("litellm.callbacks", list(callbacks)):
        served: Final = async_data_generator(upstream(), UserAPIKeyAuth(api_key="azure_text_moderation_api_key"), {})
        return tuple([frame.decode() if isinstance(frame, bytes) else str(frame) async for frame in served])


def _streaming_guardrail() -> AzureContentSafetyTextModerationGuardrail:
    return AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
        event_hook=GuardrailEventHooks.post_call,
        default_on=True,
    )


@pytest.mark.asyncio
async def test_banned_word_split_across_streamed_chunks_ends_the_stream_with_a_readable_error() -> None:
    guardrail: Final = _streaming_guardrail()
    with patch.object(guardrail.async_handler, "post", side_effect=_moderation_flagging("banana")):
        frames: Final = await _served_frames((guardrail,), "ban", "ana")

    events: Final = [json.loads(frame.removeprefix("data: ")) for frame in frames if frame.startswith("data: {")]
    assert events[0]["choices"][0]["delta"]["content"] == "ban"
    assert "Hate" in events[-1]["error"]["message"]
    assert frames[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_stream_blocked_by_text_moderation_reaches_failure_callbacks() -> None:
    guardrail: Final = _streaming_guardrail()
    recorder: Final = _FailureRecorder()
    with patch.object(guardrail.async_handler, "post", side_effect=_moderation_flagging("banana")):
        await _served_frames((guardrail, recorder), "ban", "ana")

    assert len(recorder.failures) == 1
    assert isinstance(recorder.failures[0], HTTPException)
    assert "Hate" in str(recorder.failures[0].detail)


def test_split_text_by_words():
    """Test the word-based text splitting functionality."""
    guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="test",
        api_key="test_key",
        api_base="test_base",
    )

    # Test short text (no splitting needed)
    short_text = "Hello world"
    chunks = guardrail.split_text_by_words(short_text, 100)
    assert len(chunks) == 1
    assert chunks[0] == short_text

    # Test text that needs splitting
    text = "word1 word2 word3 word4 word5"
    chunks = guardrail.split_text_by_words(text, 20)
    assert len(chunks) > 1
    # Verify no word is broken
    for chunk in chunks:
        assert "word1" in chunk or "word2" in chunk or "word3" in chunk or "word4" in chunk or "word5" in chunk

    # Test with very long single word (edge case)
    long_word = "supercalifragilisticexpialidocious" * 10
    chunks = guardrail.split_text_by_words(long_word, 50)
    assert len(chunks) > 1
    # Each chunk should be exactly 50 chars except possibly the last
    for i, chunk in enumerate(chunks[:-1]):
        assert len(chunk) == 50

    # Test empty string
    chunks = guardrail.split_text_by_words("", 100)
    assert chunks == [""]

    # Test with punctuation and special characters
    text_with_punctuation = "Hello, world! How are you? I'm fine."
    chunks = guardrail.split_text_by_words(text_with_punctuation, 30)
    # Verify no word is broken across chunks
    assert "".join(chunks) == text_with_punctuation
    for chunk in chunks:
        assert len(chunk) <= 30


def test_split_text_preserves_content():
    """Test that splitting and recombining preserves the original content exactly."""
    guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="test",
        api_key="test_key",
        api_base="test_base",
    )

    original_text = "The quick brown fox jumps over the lazy dog. " * 100
    chunks = guardrail.split_text_by_words(original_text, 1000)

    # Whitespace-preserving split: concatenation reproduces original exactly
    assert "".join(chunks) == original_text


def test_split_preserves_whitespace():
    """Test that newlines, tabs, and multiple spaces are preserved in chunks."""
    guardrail = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="test",
        api_key="test_key",
        api_base="test_base",
    )

    # Text with mixed whitespace that needs splitting
    text = "hello\n\nworld\t\tfoo   bar"
    chunks = guardrail.split_text_by_words(text, 15)
    assert len(chunks) > 1
    # Exact reconstruction
    assert "".join(chunks) == text

    # Longer text with varied whitespace
    original = ("line one\n" + "line two\t\tcol\n" + "  indented\n") * 200
    chunks = guardrail.split_text_by_words(original, 500)
    assert "".join(chunks) == original


def _moderation_response(severity):
    response = Mock()
    response.json.return_value = {
        "blocklistsMatch": [],
        "categoriesAnalysis": [{"category": "Hate", "severity": severity}],
    }
    return response


def _moderation_guardrail(api_base: str = "azure_text_moderation_api_base"):
    return AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base=api_base,
    )


def _moderation_http_response(severity: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={"blocklistsMatch": [], "categoriesAnalysis": [{"category": "Hate", "severity": severity}]},
    )


def _standard_guardrail_entry(data: dict[str, object]) -> dict[str, JsonValue]:
    metadata: Final = TypeAdapter(dict[str, JsonValue]).validate_python(data["metadata"])
    entries: Final = metadata["standard_logging_guardrail_information"]
    assert isinstance(entries, list) and len(entries) == 1
    return TypeAdapter(dict[str, JsonValue]).validate_python(entries[0])


@pytest.mark.asyncio
async def test_text_moderation_scans_tuple_messages() -> None:
    guardrail: Final = _moderation_guardrail("https://azure-content-safety.example")
    prompt: Final = "synthetic tuple prompt"
    data: Final[dict[str, object]] = {"messages": ({"role": "user", "content": prompt},)}
    azure_response: Final = _moderation_http_response(0)
    azure_http_handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(lambda _request: azure_response))
    guardrail.async_handler = azure_http_handler

    try:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )
        request_body: Final = TypeAdapter(dict[str, JsonValue]).validate_json(azure_response.request.read())
    finally:
        await azure_http_handler.close()

    assert request_body["text"] == prompt


@pytest.mark.asyncio
async def test_text_moderation_dispatches_to_subclass_get_user_prompt_override() -> None:
    class AllTurnsTextModeration(AzureContentSafetyTextModerationGuardrail):
        def get_user_prompt(self, messages: list[AllMessageValues]) -> str:
            return "\n".join(
                message["content"]
                for message in messages
                if isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
            )

    guardrail: Final = AllTurnsTextModeration(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="https://azure-content-safety.example",
    )
    first_prompt: Final = "synthetic first user turn"
    expected_prompt: Final = first_prompt + "\nbenign final user turn"
    data: Final[dict[str, object]] = {
        "messages": [
            {"role": "user", "content": first_prompt},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "benign final user turn"},
        ]
    }
    azure_response: Final = _moderation_http_response(0)
    azure_http_handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(lambda _request: azure_response))
    guardrail.async_handler = azure_http_handler

    try:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )
        request_body: Final = TypeAdapter(dict[str, JsonValue]).validate_json(azure_response.request.read())
    finally:
        await azure_http_handler.close()

    assert request_body["text"] == expected_prompt


@pytest.mark.asyncio
async def test_text_moderation_subclass_can_call_get_user_prompt() -> None:
    class RequiringTextModeration(AzureContentSafetyTextModerationGuardrail):
        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: dict[str, object],
            call_type: CallTypesLiteral,
        ) -> dict[str, object] | None:
            messages: Final = cast(list[AllMessageValues], data["messages"])  # cast-ok: chat input
            user_prompt: Final = self.get_user_prompt(messages)
            assert user_prompt
            return await super().async_pre_call_hook(user_api_key_dict, cache, data, call_type)

    guardrail: Final = RequiringTextModeration(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="https://azure-content-safety.example",
    )
    prompt: Final = "synthetic direct method prompt"
    data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": prompt}]}
    azure_response: Final = _moderation_http_response(0)
    azure_http_handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(lambda _request: azure_response))
    guardrail.async_handler = azure_http_handler

    try:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )
        request_body: Final = TypeAdapter(dict[str, JsonValue]).validate_json(azure_response.request.read())
    finally:
        await azure_http_handler.close()

    assert request_body["text"] == prompt


@pytest.mark.asyncio
async def test_text_moderation_messages_less_embeddings_return_data_and_log_allow() -> None:
    guardrail: Final = _moderation_guardrail()
    data: Final[dict[str, object]] = {"input": "synthetic embedding input", "metadata": {}}

    def fail_on_azure_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("unexpected Azure request")

    azure_http_handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(fail_on_azure_request))
    guardrail.async_handler = azure_http_handler

    try:
        result: Final = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            cache=DualCache(),
            data=data,
            call_type="embedding",
        )
    finally:
        await azure_http_handler.close()

    entry: Final = _standard_guardrail_entry(data)
    assert entry["guardrail_response"] == "allow"
    assert result is data


@pytest.mark.asyncio
async def test_apply_guardrail_scans_every_text():
    """/guardrails/apply_guardrail reaches this method directly. Inheriting the base
    implementation returns the caller's text unscanned, so the endpoint answers 200 for
    a payload Azure would reject."""
    guardrail = _moderation_guardrail()

    with patch.object(guardrail.async_handler, "post", return_value=_moderation_response(0)) as mock_post:
        result = await guardrail.apply_guardrail(
            inputs={"texts": ["hello there", "and again"]},
            request_data={},
            input_type="request",
        )

    assert mock_post.call_count == 2
    assert [call.kwargs["json"]["text"] for call in mock_post.call_args_list] == ["hello there", "and again"]
    assert result == {"texts": ["hello there", "and again"]}


@pytest.mark.asyncio
async def test_apply_guardrail_raises_on_detection_in_any_text():
    guardrail = _moderation_guardrail()

    with patch.object(guardrail.async_handler, "post", side_effect=[_moderation_response(0), _moderation_response(6)]):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs={"texts": ["hello there", "something hateful"]},
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_apply_guardrail_skips_blank_texts():
    guardrail = _moderation_guardrail()

    with patch.object(guardrail.async_handler, "post") as mock_post:
        result = await guardrail.apply_guardrail(inputs={"texts": ["", ""]}, request_data={}, input_type="request")

    mock_post.assert_not_called()
    assert result == {"texts": ["", ""]}


@pytest.mark.asyncio
async def test_apply_guardrail_handles_missing_texts_key():
    guardrail = _moderation_guardrail()

    with patch.object(guardrail.async_handler, "post") as mock_post:
        result = await guardrail.apply_guardrail(inputs={"images": ["x"]}, request_data={}, input_type="request")

    mock_post.assert_not_called()
    assert result == {"images": ["x"]}


@pytest.mark.asyncio
async def test_initialize_guardrail_without_api_key_authenticates_with_entra(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    guardrail: Final = initialize_guardrail(
        LitellmParams(guardrail="azure/text_moderations", mode="pre_call", api_base=api_base),
        {"guardrail_name": "azure-text-moderation"},
        entra_token_provider=lambda: "entra-token",
    )

    assert isinstance(guardrail, AzureContentSafetyTextModerationGuardrail)
    assert guardrail.api_key is None
    assert guardrail.api_base == api_base

    guardrail.async_handler = handler
    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].headers["Authorization"] == "Bearer entra-token"


@pytest.mark.asyncio
async def test_config_without_api_version_uses_the_content_safety_default(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    guardrail: Final = initialize_guardrail(
        LitellmParams(guardrail="azure/text_moderations", mode="pre_call", api_base=api_base),
        {"guardrail_name": "azure-text-moderation"},
        entra_token_provider=lambda: "entra-token",
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].url.params["api-version"] == "2024-09-01"


@pytest.mark.asyncio
async def test_config_moderation_options_still_reach_the_request(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    guardrail: Final = initialize_guardrail(
        LitellmParams(
            guardrail="azure/text_moderations",
            mode="pre_call",
            api_base=api_base,
            outputType="EightSeverityLevels",
            blocklistNames=["my-blocklist"],
        ),
        {"guardrail_name": "azure-text-moderation"},
        entra_token_provider=lambda: "entra-token",
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    body: Final = json.loads(sent[0].content)
    assert body["outputType"] == "EightSeverityLevels"
    assert body["blocklistNames"] == ["my-blocklist"]


@pytest.mark.asyncio
async def test_config_without_api_version_calls_documented_azure_api_version():
    handler = InMemoryGuardrailHandler()
    registered = handler.initialize_guardrail(
        guardrail={
            "guardrail_name": "azure-text-moderation-no-api-version",
            "litellm_params": {
                "guardrail": "azure/text_moderations",
                "mode": "pre_call",
                "api_key": "azure_text_moderation_api_key",
                "api_base": "https://example.cognitiveservices.azure.com",
            },
        }
    )
    assert registered is not None
    guardrail = handler.guardrail_id_to_custom_guardrail[registered["guardrail_id"]]
    assert isinstance(guardrail, AzureContentSafetyTextModerationGuardrail)

    with patch.object(guardrail.async_handler, "post", return_value=_moderation_response(0)) as mock_post:
        result = await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert result == {"texts": ["hello"]}
    assert mock_post.call_args.kwargs["url"] == (
        "https://example.cognitiveservices.azure.com/contentsafety/text:analyze?api-version=2024-09-01"
    )


@pytest.mark.parametrize(
    ("stored_api_version", "expected_api_version"),
    [("v1", "2024-09-01"), ("2023-10-01", "2023-10-01")],
)
@pytest.mark.asyncio
async def test_guardrail_loaded_with_stored_api_version_calls_azure_at(stored_api_version, expected_api_version):
    handler = InMemoryGuardrailHandler()
    registered = handler.initialize_guardrail(
        guardrail={
            "guardrail_name": f"azure-text-moderation-stored-{stored_api_version}",
            "litellm_params": {
                "guardrail": "azure/text_moderations",
                "mode": "pre_call",
                "api_key": "azure_text_moderation_api_key",
                "api_base": "https://example.cognitiveservices.azure.com",
                "api_version": stored_api_version,
            },
        }
    )
    assert registered is not None
    guardrail = handler.guardrail_id_to_custom_guardrail[registered["guardrail_id"]]

    with patch.object(guardrail.async_handler, "post", return_value=_moderation_response(0)) as mock_post:
        result = await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert result == {"texts": ["hello"]}
    assert mock_post.call_args.kwargs["url"] == (
        f"https://example.cognitiveservices.azure.com/contentsafety/text:analyze?api-version={expected_api_version}"
    )


_TOOL_OUTPUT: Final = "the lookup tool returned this text"
_ASSISTANT_TOOL_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
}


def _threshold_moderation_guardrail() -> AzureContentSafetyTextModerationGuardrail:
    return AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base="azure_text_moderation_api_base",
        severity_threshold=4,
    )


@pytest.mark.parametrize(
    ("call_type", "data"),
    [
        pytest.param(
            "acompletion",
            {
                "messages": [
                    {"role": "user", "content": "look it up"},
                    _ASSISTANT_TOOL_CALL,
                    {"role": "tool", "tool_call_id": "call_1", "content": _TOOL_OUTPUT},
                ]
            },
            id="chat-tool-turn",
        ),
        pytest.param(
            "anthropic_messages",
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": _TOOL_OUTPUT}],
                            }
                        ],
                    },
                ]
            },
            id="anthropic-tool-result",
        ),
        pytest.param(
            "aresponses",
            {
                "input": [
                    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": _TOOL_OUTPUT},
                ]
            },
            id="responses-function-call-output",
        ),
    ],
)
@pytest.mark.asyncio
async def test_text_moderation_blocks_a_flagged_current_turn_tool_output(
    call_type: CallTypesLiteral, data: dict[str, object]
) -> None:
    guardrail: Final = _threshold_moderation_guardrail()

    with patch.object(guardrail.async_handler, "post", side_effect=_moderation_flagging(_TOOL_OUTPUT)) as mock_post:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=DualCache(),
                data=data,
                call_type=call_type,
            )

    assert exc_info.value.status_code == 400
    assert [call.kwargs["json"]["text"] for call in mock_post.call_args_list] == [_TOOL_OUTPUT]


@pytest.mark.asyncio
async def test_text_moderation_screens_the_user_prompt_then_each_current_turn_tool_output() -> None:
    guardrail: Final = _threshold_moderation_guardrail()
    data: Final[dict[str, object]] = {
        "messages": [
            _ASSISTANT_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "earlier tool output"},
            _ASSISTANT_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
            {"role": "user", "content": "and then?"},
        ]
    }

    with patch.object(guardrail.async_handler, "post", side_effect=_moderation_flagging("not sent")) as mock_post:
        result: Final = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
            cache=DualCache(),
            data=data,
            call_type="acompletion",
        )

    assert result is None
    assert [call.kwargs["json"]["text"] for call in mock_post.call_args_list] == [
        "and then?",
        "first tool output",
        "second tool output",
    ]


@pytest.mark.parametrize(
    ("skip_tool_message_in_guardrail", "expected_texts"),
    [
        pytest.param(None, ["and then?", _TOOL_OUTPUT], id="screened"),
        pytest.param(True, ["and then?"], id="skipped"),
    ],
)
@pytest.mark.asyncio
async def test_skip_tool_message_in_guardrail_turns_off_tool_output_moderation(
    skip_tool_message_in_guardrail: bool | None, expected_texts: list[str]
) -> None:
    handler: Final = InMemoryGuardrailHandler()
    registered: Final = handler.initialize_guardrail(
        guardrail={
            "guardrail_name": f"azure-text-moderation-skip-tools-{skip_tool_message_in_guardrail}",
            "litellm_params": {
                "guardrail": "azure/text_moderations",
                "mode": "pre_call",
                "api_key": "azure_text_moderation_api_key",
                "api_base": "https://example.cognitiveservices.azure.com",
                "skip_tool_message_in_guardrail": skip_tool_message_in_guardrail,
            },
        }
    )
    assert registered is not None
    guardrail: Final = handler.guardrail_id_to_custom_guardrail[registered["guardrail_id"]]
    assert isinstance(guardrail, AzureContentSafetyTextModerationGuardrail)

    with patch.object(guardrail.async_handler, "post", return_value=_moderation_response(0)) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
            cache=DualCache(),
            data={
                "messages": [
                    _ASSISTANT_TOOL_CALL,
                    {"role": "tool", "tool_call_id": "call_1", "content": _TOOL_OUTPUT},
                    {"role": "user", "content": "and then?"},
                ]
            },
            call_type="acompletion",
        )

    assert [call.kwargs["json"]["text"] for call in mock_post.call_args_list] == expected_texts


@pytest.mark.asyncio
async def test_text_moderation_warns_and_calls_nothing_without_a_user_prompt_or_tool_output(
    caplog: pytest.LogCaptureFixture,
) -> None:
    guardrail: Final = _threshold_moderation_guardrail()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with patch.object(guardrail.async_handler, "post") as mock_post:
            result: Final = await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
                cache=DualCache(),
                data={"messages": [{"role": "assistant", "content": "hello"}]},
                call_type="acompletion",
            )

    assert result is None
    mock_post.assert_not_called()
    assert "Azure Text Moderation: No text found" in caplog.messages


class _StaggeredModeration:
    def __init__(self, answers: Mapping[str, tuple[int, str, int]]) -> None:
        self.answers = answers
        self.in_flight = 0
        self.peak_in_flight = 0
        self.answered: list[str] = []  # mutable-ok: answer order the test reads back

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        text: Final = json.loads(request.content)["text"]
        yields, category, severity = self.answers[text]
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        for _ in range(yields):
            await asyncio.sleep(0)
        self.in_flight -= 1
        self.answered.append(text)
        return httpx.Response(
            200, json={"blocklistsMatch": [], "categoriesAnalysis": [{"category": category, "severity": severity}]}
        )


@pytest.mark.asyncio
async def test_text_moderation_screens_the_prompt_first_then_tool_outputs_at_once_in_input_order(
    api_base: str,
) -> None:
    azure: Final = _StaggeredModeration(
        {"and then?": (1, "Hate", 0), "first tool output": (5, "Hate", 6), "second tool output": (0, "Violence", 6)}
    )
    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure_text_moderation",
        api_key="azure_text_moderation_api_key",
        api_base=api_base,
        severity_threshold=4,
    )
    guardrail.async_handler = AsyncHTTPHandler(transport=httpx.MockTransport(azure))

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="azure_text_moderation_api_key"),
            cache=DualCache(),
            data={
                "messages": [
                    _ASSISTANT_TOOL_CALL,
                    {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
                    {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
                    {"role": "user", "content": "and then?"},
                ]
            },
            call_type="acompletion",
        )

    assert exc_info.value.detail == {
        "error": "Azure Content Safety Guardrail: Hate crossed severity 4, Got severity: 6",
    }
    assert azure.peak_in_flight == 2
    assert azure.answered == ["and then?", "second tool output", "first tool output"]
