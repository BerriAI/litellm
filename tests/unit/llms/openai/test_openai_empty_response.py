"""
Test for issue #17209: Clearer error when LLM endpoint returns empty response
"""

import asyncio
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from openai._legacy_response import LegacyAPIResponse

from litellm.litellm_core_utils.exception_mapping_utils import ExceptionCheckers
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.common_utils import OpenAIError
from litellm.llms.openai.openai import OpenAIChatCompletion


class TestEmptyResponseHandling:
    """Test that empty/invalid responses from LLM endpoints produce clear error messages"""

    def test_sync_empty_string_response_raises_clear_error(self):
        """
        Test that when an OpenAI-compatible endpoint returns an empty string,
        we get a clear error instead of "'str' object has no attribute 'model_dump'"
        """
        openai_chat = OpenAIChatCompletion()

        # Mock the raw response to return an empty string from parse()
        mock_raw_response = MagicMock(spec=LegacyAPIResponse)
        mock_raw_response.headers = {}
        mock_raw_response.parse.return_value = ""  # Empty string response

        mock_client = MagicMock()
        mock_client.post.return_value = (
            mock_raw_response
        )

        with pytest.raises(OpenAIError) as exc_info:
            openai_chat.make_sync_openai_chat_completion_request(
                openai_client=mock_client,
                data={"messages": [{"role": "user", "content": "test"}]},
                timeout=30,
                logging_obj=MagicMock(),
            )

        assert "Empty or invalid response from LLM endpoint" in str(exc_info.value)
        assert "Check the reverse proxy or model server configuration" in str(
            exc_info.value
        )

    def test_sync_rate_limit_page_is_classified_as_a_rate_limit_without_its_text(self):
        page: Final = "Rate limit reached for requests. Please try again in 20s."
        mock_raw_response: Final = MagicMock(spec=LegacyAPIResponse)
        mock_raw_response.headers = {}
        mock_raw_response.parse.return_value = page
        mock_client: Final = MagicMock()
        mock_client.post.return_value = mock_raw_response

        with pytest.raises(OpenAIError) as exc_info:
            OpenAIChatCompletion().make_sync_openai_chat_completion_request(
                openai_client=mock_client,
                data={"messages": [{"role": "user", "content": "test"}]},
                timeout=30,
                logging_obj=MagicMock(),
            )

        assert ExceptionCheckers.is_error_str_rate_limit(str(exc_info.value), status_code=200)
        assert page not in str(exc_info.value)

    def test_sync_none_response_raises_clear_error(self):
        """Test that None response also produces a clear error"""
        openai_chat = OpenAIChatCompletion()

        mock_raw_response = MagicMock(spec=LegacyAPIResponse)
        mock_raw_response.headers = {}
        mock_raw_response.parse.return_value = None

        mock_client = MagicMock()
        mock_client.post.return_value = (
            mock_raw_response
        )

        with pytest.raises(OpenAIError) as exc_info:
            openai_chat.make_sync_openai_chat_completion_request(
                openai_client=mock_client,
                data={"messages": [{"role": "user", "content": "test"}]},
                timeout=30,
                logging_obj=MagicMock(),
            )

        assert "Empty or invalid response from LLM endpoint" in str(exc_info.value)

    def test_valid_response_passes_through(self):
        """Test that a valid response with model_dump passes through correctly"""
        openai_chat = OpenAIChatCompletion()

        # Create a mock response that has model_dump (like a real Pydantic model)
        mock_response = MagicMock()
        mock_response.model_dump.return_value = {"choices": []}

        mock_raw_response = MagicMock(spec=LegacyAPIResponse)
        mock_raw_response.headers = {"x-request-id": "123"}
        mock_raw_response.parse.return_value = mock_response

        mock_client = MagicMock()
        mock_client.post.return_value = (
            mock_raw_response
        )

        headers, response = openai_chat.make_sync_openai_chat_completion_request(
            openai_client=mock_client,
            data={"messages": [{"role": "user", "content": "test"}]},
            timeout=30,
            logging_obj=MagicMock(),
        )

        assert response == mock_response
        assert headers == {"x-request-id": "123"}

    def test_sync_streaming_response_passes_through_without_model_dump(self):
        """
        Test that streaming responses (which don't have model_dump) pass through
        correctly without raising an error. This validates the fix for VLLM streaming.
        """
        openai_chat = OpenAIChatCompletion()

        # Create a mock response WITHOUT model_dump (like an AsyncStream/Iterator)
        mock_stream = MagicMock(spec=[])  # spec=[] means no attributes

        mock_raw_response = MagicMock(spec=LegacyAPIResponse)
        mock_raw_response.headers = {"x-request-id": "123"}
        mock_raw_response.parse.return_value = mock_stream

        mock_client = MagicMock()
        mock_client.post.return_value = (
            mock_raw_response
        )

        # Key: data has stream=True - this should bypass the model_dump check
        headers, response = openai_chat.make_sync_openai_chat_completion_request(
            openai_client=mock_client,
            data={"messages": [{"role": "user", "content": "test"}], "stream": True},
            timeout=30,
            logging_obj=MagicMock(),
        )

        assert response == mock_stream
        assert headers == {"x-request-id": "123"}


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"


def _reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=_REPLY_TEXT.encode(), headers={"content-type": "text/plain"})


def _schema_violating_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"id": _REPLY_TEXT})


def _logging_obj() -> Logging:
    return Logging(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="openai-empty-response",
        function_id="openai-empty-response",
    )


def _sync_request(handler: Callable[[httpx.Request], httpx.Response], strict: bool) -> object:
    client: Final = OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _strict_response_validation=strict,
    )
    return OpenAIChatCompletion().make_sync_openai_chat_completion_request(
        openai_client=client,
        data={"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}]},
        timeout=30.0,
        logging_obj=_logging_obj(),
    )


def _async_request(handler: Callable[[httpx.Request], httpx.Response], strict: bool) -> object:
    client: Final = AsyncOpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        _strict_response_validation=strict,
    )
    return asyncio.run(
        OpenAIChatCompletion().make_openai_chat_completion_request(
            openai_aclient=client,
            data={"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}]},
            timeout=30.0,
            logging_obj=_logging_obj(),
        )
    )


@pytest.mark.parametrize(
    ("send", "handler", "strict", "expected_type", "names_the_failure"),
    [
        (_sync_request, _reply, False, OpenAIError, "Received str instead of a chat completion"),
        (_async_request, _reply, False, OpenAIError, "Received str instead of a chat completion"),
        (_sync_request, _schema_violating_reply, True, Exception, "error - APIResponseValidationError"),
    ],
    ids=["sync-non-json-reply", "async-non-json-reply", "sync-strict-schema-violation"],
)
def test_unusable_chat_reply_keeps_the_reply_out_of_the_error(
    send: Callable[[Callable[[httpx.Request], httpx.Response], bool], object],
    handler: Callable[[httpx.Request], httpx.Response],
    strict: bool,
    expected_type: type[Exception],
    names_the_failure: str,
) -> None:
    with pytest.raises(expected_type) as raised:
        send(handler, strict)

    assert _REPLY_TEXT not in str(raised.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))
    assert names_the_failure in str(raised.value)
    assert getattr(raised.value, "status_code", 500) == 500
