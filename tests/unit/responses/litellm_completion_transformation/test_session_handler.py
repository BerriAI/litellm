import json
from collections.abc import Callable, Mapping
from itertools import chain
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.constants import LITELLM_TRUNCATED_PAYLOAD_FIELD, REDACTED_BY_LITELLM
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload
from litellm.litellm_core_utils.tool_fields import chat_member_name, truncate_tool_name
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.spend_tracking.spend_tracking_utils import (
    _get_proxy_server_request_for_spend_logs_payload,
    _sanitize_request_body_for_spend_logs_payload,
)
from litellm.responses.litellm_completion_transformation import session_handler
from litellm.responses.litellm_completion_transformation.session_handler import (
    ResponsesSessionHandler,
    _normalize_redacted_tool_call_arguments,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    ChatCompletionSession,
    LiteLLMCompletionResponsesConfig,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.router import RetryPolicy
from litellm.types.utils import Message


@pytest.mark.asyncio
async def test_get_chat_completion_message_history_for_previous_response_id():
    """
    Test get_chat_completion_message_history_for_previous_response_id with mock data
    """
    # Mock data based on the provided spend logs (simplified version)
    mock_spend_logs = [
        {
            "request_id": "chatcmpl-935b8dad-fdc2-466e-a8ca-e26e5a8a21bb",
            "call_type": "aresponses",
            "api_key": "sk-test-mock-api-key-123",
            "spend": 0.004803,
            "total_tokens": 329,
            "prompt_tokens": 11,
            "completion_tokens": 318,
            "startTime": "2025-05-30T03:17:06.703+00:00",
            "endTime": "2025-05-30T03:17:11.894+00:00",
            "model": "claude-sonnet-4-5-20250929",
            "session_id": "a96757c4-c6dc-4c76-b37e-e7dfa526b701",
            "proxy_server_request": {
                "input": "who is Michael Jordan",
                "model": "anthropic/claude-sonnet-4-5-20250929",
            },
            "response": {
                "id": "chatcmpl-935b8dad-fdc2-466e-a8ca-e26e5a8a21bb",
                "model": "claude-sonnet-4-5-20250929",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Michael Jordan (born February 17, 1963) is widely considered the greatest basketball player of all time. Here are some key points about him...",
                            "tool_calls": None,
                            "function_call": None,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "created": 1748575031,
                "usage": {
                    "total_tokens": 329,
                    "prompt_tokens": 11,
                    "completion_tokens": 318,
                },
            },
            "status": "success",
        },
        {
            "request_id": "chatcmpl-370760c9-39fa-4db7-b034-d1f8d933c935",
            "call_type": "aresponses",
            "api_key": "sk-test-mock-api-key-123",
            "spend": 0.010437,
            "total_tokens": 967,
            "prompt_tokens": 339,
            "completion_tokens": 628,
            "startTime": "2025-05-30T03:17:28.600+00:00",
            "endTime": "2025-05-30T03:17:39.921+00:00",
            "model": "claude-sonnet-4-5-20250929",
            "session_id": "a96757c4-c6dc-4c76-b37e-e7dfa526b701",
            "proxy_server_request": {
                "input": "can you tell me more about him",
                "model": "anthropic/claude-sonnet-4-5-20250929",
                "previous_response_id": "resp_bGl0ZWxsbTpjdXN0b21fbGxtX3Byb3ZpZGVyOmFudGhyb3BpYzttb2RlbF9pZDplMGYzMDJhMTQxMmU3ODQ3MGViYjI4Y2JlZDAxZmZmNWY4OGMwZDMzMWM2NjdlOWYyYmE0YjQxM2M2ZmJkMjgyO3Jlc3BvbnNlX2lkOmNoYXRjbXBsLTkzNWI4ZGFkLWZkYzItNDY2ZS1hOGNhLWUyNmU1YThhMjFiYg==",
            },
            "response": {
                "id": "chatcmpl-370760c9-39fa-4db7-b034-d1f8d933c935",
                "model": "claude-sonnet-4-5-20250929",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Here's more detailed information about Michael Jordan...",
                            "tool_calls": None,
                            "function_call": None,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "created": 1748575059,
                "usage": {
                    "total_tokens": 967,
                    "prompt_tokens": 339,
                    "completion_tokens": 628,
                },
            },
            "status": "success",
        },
    ]

    # Mock the get_all_spend_logs_for_previous_response_id method
    with patch.object(
        ResponsesSessionHandler,
        "get_all_spend_logs_for_previous_response_id",
        new_callable=AsyncMock,
    ) as mock_get_spend_logs:
        mock_get_spend_logs.return_value = mock_spend_logs

        # Test the function
        previous_response_id = "chatcmpl-935b8dad-fdc2-466e-a8ca-e26e5a8a21bb"
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            previous_response_id
        )

        # Verify the mock was called with correct parameters
        mock_get_spend_logs.assert_called_once_with(previous_response_id, ())

        # Verify the returned ChatCompletionSession structure
        assert "messages" in result
        assert "litellm_session_id" in result

        # Verify session_id is extracted correctly
        assert result["litellm_session_id"] == "a96757c4-c6dc-4c76-b37e-e7dfa526b701"

        # Verify messages structure
        messages = result["messages"]
        assert len(messages) == 4  # 2 user messages + 2 assistant messages

        # Check the message sequence
        # First user message
        assert messages[0].get("role") == "user"
        assert messages[0].get("content") == "who is Michael Jordan"

        # First assistant response
        assert messages[1].get("role") == "assistant"
        content_1 = messages[1].get("content", "")
        if isinstance(content_1, str):
            assert "Michael Jordan" in content_1
            assert content_1.startswith("Michael Jordan (born February 17, 1963)")

        # Second user message
        assert messages[2].get("role") == "user"
        assert messages[2].get("content") == "can you tell me more about him"

        # Second assistant response
        assert messages[3].get("role") == "assistant"
        content_3 = messages[3].get("content", "")
        if isinstance(content_3, str):
            assert "Here's more detailed information about Michael Jordan" in content_3


@pytest.mark.asyncio
async def test_get_chat_completion_message_history_empty_spend_logs():
    """
    Test get_chat_completion_message_history_for_previous_response_id with empty spend logs
    """
    with patch.object(
        ResponsesSessionHandler,
        "get_all_spend_logs_for_previous_response_id",
        new_callable=AsyncMock,
    ) as mock_get_spend_logs:
        mock_get_spend_logs.return_value = []

        previous_response_id = "non-existent-id"
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            previous_response_id
        )

        # Verify empty result structure
        assert result.get("messages") == []
        assert result.get("litellm_session_id") is None


@pytest.mark.asyncio
async def test_e2e_cold_storage_successful_retrieval():
    """
    Test end-to-end cold storage functionality with successful retrieval of full proxy request from cold storage.
    """
    # Mock spend logs with cold storage object key in metadata
    mock_spend_logs = [
        {
            "request_id": "chatcmpl-test-123",
            "session_id": "session-456",
            "metadata": '{"cold_storage_object_key": "s3://test-bucket/requests/session_456_req1.json"}',
            "proxy_server_request": '{"litellm_truncated": true}',  # Truncated payload
            "response": {
                "id": "chatcmpl-test-123",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "I am an AI assistant.",
                        },
                    }
                ],
            },
        }
    ]

    # Full proxy request data from cold storage
    full_proxy_request = {
        "input": "Hello, who are you?",
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello, who are you?"}],
    }

    with (
        patch.object(
            ResponsesSessionHandler,
            "get_all_spend_logs_for_previous_response_id",
            new_callable=AsyncMock,
        ) as mock_get_spend_logs,
        patch.object(session_handler, "COLD_STORAGE_HANDLER") as mock_cold_storage,
        patch("litellm.cold_storage_custom_logger", return_value="s3"),
    ):

        # Setup mocks
        mock_get_spend_logs.return_value = mock_spend_logs
        mock_cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = (
            AsyncMock(return_value=full_proxy_request)
        )

        # Call the main function
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "chatcmpl-test-123"
        )

        # Verify cold storage was called with correct object key
        mock_cold_storage.get_proxy_server_request_from_cold_storage_with_object_key.assert_called_once_with(
            object_key="s3://test-bucket/requests/session_456_req1.json"
        )

        # Verify result structure
        assert result.get("litellm_session_id") == "session-456"
        assert len(result.get("messages", [])) >= 1  # At least the assistant response


@pytest.mark.asyncio
async def test_e2e_cold_storage_fallback_to_truncated_payload():
    """
    Test end-to-end cold storage functionality when object key is missing, falling back to truncated payload.
    """
    # Mock spend logs without cold storage object key
    mock_spend_logs = [
        {
            "request_id": "chatcmpl-test-789",
            "session_id": "session-999",
            "metadata": '{"user_api_key": "test-key"}',  # No cold storage object key
            "proxy_server_request": '{"input": "Truncated message", "model": "gpt-4"}',  # Regular payload
            "response": {
                "id": "chatcmpl-test-789",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "This is a response.",
                        },
                    }
                ],
            },
        }
    ]

    with (
        patch.object(
            ResponsesSessionHandler,
            "get_all_spend_logs_for_previous_response_id",
            new_callable=AsyncMock,
        ) as mock_get_spend_logs,
        patch.object(session_handler, "COLD_STORAGE_HANDLER") as mock_cold_storage,
    ):

        # Setup mocks
        mock_get_spend_logs.return_value = mock_spend_logs

        # Call the main function
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "chatcmpl-test-789"
        )

        # Verify cold storage was NOT called since no object key in metadata
        mock_cold_storage.get_proxy_server_request_from_cold_storage_with_object_key.assert_not_called()

        # Verify result structure
        assert result.get("litellm_session_id") == "session-999"
        assert len(result.get("messages", [])) >= 1  # At least the assistant response


@pytest.mark.asyncio
async def test_should_check_cold_storage_for_full_payload():
    """
    Test _should_check_cold_storage_for_full_payload returns True for proxy server requests with truncated content
    """

    # Test case 1: Proxy server request with truncated PDF content (should return True)
    proxy_request_with_truncated_pdf = {
        "input": [
            {
                "role": "user",
                "type": "message",
                "content": [
                    {
                        "text": "what was datadogs largest source of operating cash ? quote the section you saw ",
                        "type": "input_text",
                    },
                    {
                        "type": "input_image",
                        "image_url": "data:application/pdf;base64,JVBERi0xLjcKJYGBgYEKCjcgMCBvYmoKPDwKL0ZpbHRlciAvRmxhdGVEZWNvZGUKL0xlbmd0aCA1NjcxCj4+CnN0cmVhbQp4nO1dW4/cthV+31+h5wKVeb8AhoG9Bn0I0DYL9NlInQBFHKSpA+Tnl5qRNNRIn8ij4WpnbdqAsRaX90Oe23cOWyH94U/Dwt+/ttF/neKt59675sfPN/+9Ubp1MvwRjfAtN92fRkgn2+5jI5Xyre9++fdPN//6S/NrqCFax4XqvnVtn/631FLogjfd339+1xx/+P3nm3ffyebn/92ww2Bc46zRrGv/p5vWMOmb+N9Qb/4xtOEazn2oH3rjfV3fDTj+t6s7+zjU5XFdFxo9fPs8/CiaX26cYmc/svDjhlF+Pv7QNdT30/9wbI8dFjK0cfzhUO8wPjaOr/Eq/v/d8827vzfv37/7/v5vD6HKhw93D/c3755UI3jYuOb5p7Dsh53nYQtZqyUXugn71Dx/vnnPmHQfmuf/3HDdKhY2z8jwq8//broSjkrE/aHEtZIxZhQ/VbHHKqoVQhsv7KmKgyUWdcPkoUSHaYgwmmhk5liFt85w45WcDUC0RgntpTp1o44lMhCpl95eNOZ+AI/f3988Pp9tAV/dAu5VKz0Ls+SB0vstgNNZWTUDtw1vqC65oahKctUW5gl3etg1EnXSCWplzHewG7gDoq9jWu28DYuzPB3NucmZzm3UmvFcLI/aMpcxT0w1AvUi2aFEsJZLprxMF0xIQzmXQQArRwA2Fo/YCm7P13LxdIrodIa7QIojL5zekqblloeuwkiGI3o7jk+zMEJ9vqW+NWFDtTDnU7KtCpet1WZGHqyVxjLNxPlcdcudsU648xnNOxmIY95Wf3JduAidF3q+bgtVUC/s6VAgZ/TUE9q8oD+DCwM2qA/UFD/eWqY1RrFQ61QgUYFDBRYV3GOKkSPFaEQxQqqWWRcGzZ3u... (litellm_truncated 1197576 chars)",
                    },
                ],
            }
        ],
        "model": "anthropic/claude-4-sonnet-20250514",
        "stream": True,
        "litellm_trace_id": "16b86861-c120-4ecb-865b-4d2238bfd8f0",
    }

    # Test case 2: Regular proxy request without truncation (should return False)
    proxy_request_regular = {
        "input": [
            {
                "role": "user",
                "type": "message",
                "content": "Hello, this is a regular message",
            }
        ],
        "model": "anthropic/claude-4-sonnet-20250514",
        "stream": True,
    }

    # Test case 3: Empty request (should return True)
    proxy_request_empty = {}

    # Test case 4: None request (should return True)
    proxy_request_none = None

    with patch("litellm.cold_storage_custom_logger", return_value="s3"):
        # Test case 1: Should return True for truncated content
        result1 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(
            proxy_request_with_truncated_pdf
        )
        assert (
            result1 == True
        ), "Should return True for proxy request with truncated PDF content"

        # Test case 2: Should return False for regular content
        result2 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(
            proxy_request_regular
        )
        assert (
            result2 == False
        ), "Should return False for regular proxy request without truncation"

        # Test case 3: Should return True for empty request
        result3 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(
            proxy_request_empty
        )
        assert result3 == True, "Should return True for empty proxy request"

        # Test case 4: Should return True for None request
        result4 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(
            proxy_request_none
        )
        assert result4 == True, "Should return True for None proxy request"

    # Test case 5: Should return False when cold storage is not configured
    with patch.object(litellm, "cold_storage_custom_logger", None):
        result5 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(
            proxy_request_with_truncated_pdf
        )
        assert (
            result5 == False
        ), "Should return False when cold storage is not configured, even with truncated content"


@pytest.mark.asyncio
async def test_get_chat_completion_message_history_empty_response_dict():
    """
    Test that empty response dict is handled correctly without processing.
    This tests the fix for response validation to check for empty dict responses.
    """
    from unittest.mock import AsyncMock, patch

    # Mock spend logs with empty response dict
    mock_spend_logs = [
        {
            "request_id": "chatcmpl-test-empty-response",
            "call_type": "aresponses",
            "api_key": "test_key",
            "spend": 0.001,
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "startTime": "2025-01-15T10:30:00.000+00:00",
            "endTime": "2025-01-15T10:30:01.000+00:00",
            "model": "gpt-4",
            "session_id": "test-session",
            "proxy_server_request": {"input": "test input", "model": "gpt-4"},
            "response": {},  # Empty dict - should not be processed
        }
    ]

    with patch.object(
        ResponsesSessionHandler, "get_all_spend_logs_for_previous_response_id"
    ) as mock_get_spend_logs:
        mock_get_spend_logs.return_value = mock_spend_logs

        # Call the function
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "chatcmpl-test-empty-response"
        )

        # Verify that user message was added but no assistant response
        # Since response is empty dict, no assistant response should be processed
        # But user input from proxy_server_request should still be included
        messages = result["messages"]
        assert len(messages) == 1  # Only user message, no assistant response
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "test input"

        # Verify the session was still created correctly
        assert result["litellm_session_id"] == "test-session"


def _chat_completion_response(request_id: str, content: str) -> dict:
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": 1748575031,
        "model": "claude-haiku-4-5",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


class _FakePrismaDB:
    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    async def query_raw(self, query, *args):
        self.calls.append(args)
        if not self._results:
            return []
        return list(self._results.pop(0))


class _FakePrismaClient:
    def __init__(self, results):
        self.db = _FakePrismaDB(results)


def _spend_log(request_id: str, session_id: str, prompt: str, answer: str) -> dict:
    return {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": session_id,
        "proxy_server_request": {
            "input": [{"role": "user", "content": prompt}],
            "model": "claude-bridge",
        },
        "response": _chat_completion_response(request_id, answer),
    }


@pytest.fixture
def instant_session_lookup_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm.constants, "RESPONSES_SESSION_LOOKUP_RETRY_INTERVAL", 0.0)


@pytest.mark.asyncio
async def test_message_history_reconstructs_list_shaped_input():
    """
    The Responses API sends `input` as a list of items, which is what lands in the stored
    proxy_server_request. The user turns have to survive session reconstruction.
    """
    request_id = "chatcmpl-935b8dad-fdc2-466e-a8ca-e26e5a8a21bb"
    mock_spend_logs = [
        _spend_log(
            request_id,
            "a96757c4-c6dc-4c76-b37e-e7dfa526b701",
            "Remember this: my favorite color is chartreuse.",
            "OK",
        )
    ]

    with patch.object(
        ResponsesSessionHandler,
        "get_all_spend_logs_for_previous_response_id",
        new_callable=AsyncMock,
    ) as mock_get_spend_logs:
        mock_get_spend_logs.return_value = mock_spend_logs

        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            request_id
        )

    messages = result["messages"]
    assert [(message.get("role"), message.get("content")) for message in messages] == [
        ("user", "Remember this: my favorite color is chartreuse."),
        ("assistant", "OK"),
    ]
    assert result["litellm_session_id"] == "a96757c4-c6dc-4c76-b37e-e7dfa526b701"


@pytest.mark.asyncio
async def test_message_history_retries_a_spend_log_the_batch_writer_has_not_flushed_yet(
    instant_session_lookup_retries: None,
):
    """
    A follow-up sent right after the previous turn can beat that turn's spend log to the
    DB. The lookup has to try again instead of handing back an empty conversation.
    """
    request_id = "chatcmpl-6c1f5f6c-6a2b-4c62-8d1f-0d9d4ce0a1b2"
    session_id = "b7d0a5b0-6d20-4a68-9d24-6ba0f6d1f1a3"
    spend_log = _spend_log(
        request_id,
        session_id,
        "Remember this: my favorite color is chartreuse.",
        "OK",
    )
    fake_prisma_client = _FakePrismaClient(results=[[], [spend_log]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            request_id
        )

    messages = result["messages"]
    assert [(message.get("role"), message.get("content")) for message in messages] == [
        ("user", "Remember this: my favorite color is chartreuse."),
        ("assistant", "OK"),
    ]
    assert result["litellm_session_id"] == session_id
    assert fake_prisma_client.db.calls == [([request_id],), ([request_id],)]


@pytest.mark.asyncio
async def test_message_history_reconstructs_every_turn_of_the_session_in_order():
    session_id = "5c5f9a3e-1c86-4c0e-9d7c-0a54b8a0f2f1"
    first_request_id = "chatcmpl-1111"
    second_request_id = "chatcmpl-2222"
    fake_prisma_client = _FakePrismaClient(
        results=[
            [
                _spend_log(first_request_id, session_id, "My favorite color is chartreuse.", "Got it."),
                _spend_log(second_request_id, session_id, "And my favorite city is Lisbon.", "Noted."),
            ]
        ]
    )

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            second_request_id
        )

    messages = result["messages"]
    assert [(message.get("role"), message.get("content")) for message in messages] == [
        ("user", "My favorite color is chartreuse."),
        ("assistant", "Got it."),
        ("user", "And my favorite city is Lisbon."),
        ("assistant", "Noted."),
    ]
    assert result["litellm_session_id"] == session_id


@pytest.mark.asyncio
async def test_message_history_skips_the_turns_the_provider_rejected():
    session_id: Final = "5c5f9a3e-1c86-4c0e-9d7c-0a54b8a0f2f1"
    answered_request_id: Final = "chatcmpl-1111"
    rejected_request_id: Final = "chatcmpl-2222"
    answered_turn: Final = {
        **_spend_log(answered_request_id, session_id, "What is the weather in Paris?", "Checking."),
        "status": "success",
    }
    rejected_turn: Final = {
        **_spend_log(rejected_request_id, session_id, "Never mind. Just say hello", ""),
        "status": "failure",
        "response": {},
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[answered_turn, rejected_turn]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            answered_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "What is the weather in Paris?"),
        ("assistant", "Checking."),
    ]


@pytest.mark.asyncio
async def test_session_lookup_stops_retrying_once_the_budget_is_spent(
    instant_session_lookup_retries: None,
):
    fake_prisma_client = _FakePrismaClient(results=[])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        spend_logs = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(
            "chatcmpl-does-not-exist"
        )

    assert spend_logs == []
    assert len(fake_prisma_client.db.calls) == litellm.constants.RESPONSES_SESSION_LOOKUP_MAX_ATTEMPTS


@pytest.mark.asyncio
async def test_message_history_looks_up_the_decoded_chat_completion_id():
    """
    A `previous_response_id` handed back by the proxy is base64 encoded; spend logs store
    the bare chat completion id, so that is what the lookup has to query on.
    """
    request_id = "chatcmpl-935b8dad-fdc2-466e-a8ca-e26e5a8a21bb"
    encoded_response_id = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="anthropic",
        model_id="e0f302a1412e78470ebb28cbed01fff5f88c0d331c667e9f2ba4b413c6fbd282",
        response_id=request_id,
    )
    fake_prisma_client = _FakePrismaClient(
        results=[[_spend_log(request_id, "session-a", "Hello.", "Hi.")]]
    )

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(
            encoded_response_id
        )

    assert fake_prisma_client.db.calls == [([request_id, encoded_response_id],)]


class _SpendLogTable:
    def __init__(self, rows: tuple[Mapping[str, object], ...]):
        self.rows: Final = rows

    async def query_raw(self, query: str, request_ids: list[str]) -> list[Mapping[str, object]]:
        sessions: Final = frozenset(row["session_id"] for row in self.rows if row["request_id"] in request_ids)
        return [row for row in self.rows if row["session_id"] in sessions]


class _PrismaClientWith:
    def __init__(self, db: _SpendLogTable):
        self.db: Final = db


class _TextBlock(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str


class _ChatTurn(BaseModel):
    model_config = ConfigDict(frozen=True)
    role: str
    content: tuple[_TextBlock, ...]


class _AnthropicRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    messages: tuple[_ChatTurn, ...]


def _turn(role: str, text: str) -> _ChatTurn:
    return _ChatTurn(role=role, content=(_TextBlock(text=text),))


class _RecordingAnthropic:
    def __init__(self) -> None:
        self.requests: Final[list[_AnthropicRequest]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(_AnthropicRequest.model_validate_json(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_turn_two",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "marmalade"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 2},
            },
            request=request,
        )


@pytest.mark.asyncio
async def test_bridged_turn_replays_a_turn_stored_under_its_model_encoded_id(
    instant_session_lookup_retries: None,
):
    """
    A faked Responses stream (gpt-5-pro) stores its spend log under the model-encoded id. A chat-bridge
    turn that names it by previous_response_id has to find that row, or the bridge drops the earlier turn.
    """
    encoded_response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="openai",
        model_id="pro-a",
        response_id="resp_0c75a57cdd0cd4a1006b04657b42ec87d0b94a09c5163e501c",
    )
    table: Final = _SpendLogTable(
        rows=(_spend_log(encoded_response_id, "session-pro", "Remember this code word: marmalade.", "noted"),)
    )
    provider: Final = _RecordingAnthropic()
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(provider))

    with patch("litellm.proxy.proxy_server.prisma_client", _PrismaClientWith(table)):
        await litellm.aresponses(
            model="anthropic/claude-sonnet-5-5",
            api_key="fake-api-key",
            input="What code word did I give you earlier?",
            previous_response_id=encoded_response_id,
            client=client,
        )

    assert provider.requests[0].messages == (
        _turn("user", "Remember this code word: marmalade."),
        _turn("assistant", "noted"),
        _turn("user", "What code word did I give you earlier?"),
    )


@pytest.mark.asyncio
async def test_session_lookup_does_not_retry_when_spend_logs_are_disabled(
    instant_session_lookup_retries: None,
):
    """
    A deployment that writes no spend logs has nothing to wait for, so the miss path keeps
    the single query it always had.
    """
    fake_prisma_client = _FakePrismaClient(results=[])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client), patch(
        "litellm.proxy.proxy_server.disable_spend_logs", True
    ):
        spend_logs = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(
            "chatcmpl-does-not-exist"
        )

    assert spend_logs == []
    assert fake_prisma_client.db.calls == [(["chatcmpl-does-not-exist"],)]


def test_normalize_redacted_arguments_skips_custom_tool_calls():
    """Custom tool calls have no .function; the normalizer must skip them, not crash (session replay path)."""
    message = Message(
        content=None,
        tool_calls=[
            {"id": "call_c", "type": "custom", "custom": {"name": "run_code", "input": "print(1)"}},
            {"id": "call_f", "type": "function", "function": {"name": "get_weather", "arguments": "redacted-by-litellm"}},
        ],
    )

    _normalize_redacted_tool_call_arguments(message)

    assert message.tool_calls[0].custom.input == "print(1)"
    assert message.tool_calls[1].function.arguments == "{}"


@pytest.mark.asyncio
async def test_message_history_normalizes_redacted_tool_call_arguments():
    """Sessions stored with turn_off_message_logging hold the bare sentinel
    in tool-call arguments; replay must normalize it to valid JSON."""
    mock_spend_logs = [
        {
            "request_id": "chatcmpl-redacted-1",
            "call_type": "aresponses",
            "session_id": "sess-redacted",
            "proxy_server_request": {
                "input": "what is the weather in sf",
                "model": "gpt-4o",
            },
            "response": {
                "id": "chatcmpl-redacted-1",
                "model": "gpt-4o",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": "redacted-by-litellm",
                                    },
                                }
                            ],
                            "function_call": None,
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "created": 1748575031,
                "usage": {"total_tokens": 10, "prompt_tokens": 5, "completion_tokens": 5},
            },
            "status": "success",
        }
    ]

    with patch.object(  # test-quality-ok: the handler has no DI seam for the spend-log fetch; every test in this file stubs this same boundary
        ResponsesSessionHandler,
        "get_all_spend_logs_for_previous_response_id",
        new_callable=AsyncMock,
    ) as mock_get_spend_logs:
        mock_get_spend_logs.return_value = mock_spend_logs

        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "chatcmpl-redacted-1"
        )

    assistant_message = result["messages"][-1]
    tool_call = assistant_message.tool_calls[0]
    assert tool_call.function.arguments == "{}"
    assert json.loads(tool_call.function.arguments) == {}


@pytest.mark.asyncio
async def test_message_history_replays_real_key_named_tool_payloads() -> None:
    request_id: Final = "chatcmpl-tool-payload"
    function_arguments: Final = {"sort_key": "created_at", "access_level": "admin"}
    function_output: Final = {
        "status": "active",
        "token_type": "bearer",
        "partition_key": "tenant_42",
    }
    responses_request_body: Final = {
        "model": "anthropic/claude-sonnet-4-5",
        "input": [
            {"role": "user", "content": "Fetch my account settings."},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_settings",
                "arguments": function_arguments,
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": function_output,
            },
            {"role": "user", "content": "Acknowledge with OK"},
        ],
        "aws_secret_access_key": "AKIAEXAMPLESECRET",
    }

    with patch(
        "litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs",
        return_value=True,
    ):
        proxy_server_request: Final = json.loads(
            _get_proxy_server_request_for_spend_logs_payload(
                metadata={},
                litellm_params={"proxy_server_request": {"body": responses_request_body}},
                kwargs={},
            )
        )

    spend_log: Final = {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": "session-tool-payload",
        "proxy_server_request": proxy_server_request,
        "response": _chat_completion_response(request_id, "OK"),
    }

    with patch.object(
        ResponsesSessionHandler,
        "get_all_spend_logs_for_previous_response_id",
        new_callable=AsyncMock,
    ) as mock_get_spend_logs:
        mock_get_spend_logs.return_value = [spend_log]
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            request_id
        )

    assistant_message: Final = result["messages"][1]
    tool_message: Final = result["messages"][2]
    assert json.loads(assistant_message["tool_calls"][0]["function"]["arguments"]) == function_arguments
    assert json.loads(tool_message["content"]) == function_output


def _role_and_content(message: object) -> tuple[object, object]:
    return message_field(message, "role"), message_field(message, "content")


def _tool_call_ids(message: object) -> tuple[str, ...]:
    tool_calls: Final = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
    return tuple(call["id"] if isinstance(call, dict) else call.id for call in tool_calls or ())


async def _history_from_stored_turns(
    spend_logs: tuple[dict[str, object], ...], previous_response_id: str
) -> ChatCompletionSession:
    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([spend_logs])):
        return await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            previous_response_id
        )


_WHOLE_THINKING_BLOCK: Final = {"type": "thinking", "thinking": "Count.", "signature": "Eq0BCkYI=="}
_LONG_SIGNATURE: Final = "Eq0BCkYICxgCKkB" * 2000


def _stored_cut(stored: dict[str, object]) -> dict[str, object]:
    return _sanitize_request_body_for_spend_logs_payload(stored)


def _answered_turn(message: dict[str, object], turn_input: object = "Count the triples.") -> dict[str, object]:
    return {
        "request_id": "resp_signed",
        "session_id": "session-signed",
        "proxy_server_request": json.dumps({"input": turn_input}),
        "response": {
            "id": "chatcmpl-signed",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
        },
    }


@pytest.mark.asyncio
async def test_a_turn_stored_with_a_cut_thinking_block_replays_without_it_and_says_so(
    caplog: pytest.LogCaptureFixture,
):
    cut_block: Final = _stored_cut({**_WHOLE_THINKING_BLOCK, "signature": _LONG_SIGNATURE})
    turn: Final = _answered_turn({"content": "954", "thinking_blocks": [_WHOLE_THINKING_BLOCK, cut_block]})

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        session: Final = await _history_from_stored_turns((turn,), "resp_signed")

    answer: Final = session["messages"][-1]
    assert _role_and_content(answer) == ("assistant", "954")
    assert message_field(answer, "thinking_blocks") == [_WHOLE_THINKING_BLOCK]
    assert [record.levelname for record in caplog.records if "resp_signed" in record.getMessage()] == ["WARNING"]


@pytest.mark.asyncio
async def test_a_turn_stored_whole_replays_its_signed_thinking_block_silently(caplog: pytest.LogCaptureFixture):
    signed_block: Final = {**_WHOLE_THINKING_BLOCK, "signature": _LONG_SIGNATURE}

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        session: Final = await _history_from_stored_turns(
            (_answered_turn({"content": "954", "thinking_blocks": [signed_block]}),), "resp_signed"
        )

    assert message_field(session["messages"][-1], "thinking_blocks") == [signed_block]
    assert not [record for record in caplog.records if "resp_signed" in record.getMessage()]


@pytest.mark.asyncio
async def test_a_turn_whose_stored_input_only_cut_the_id_its_tool_output_answers_replays_silently(
    caplog: pytest.LogCaptureFixture,
):
    signed_id: Final = f"call_1{THOUGHT_SIGNATURE_SEPARATOR}{_LONG_SIGNATURE}"
    stored: Final = _stored_cut({"input": [{"type": "function_call_output", "call_id": signed_id, "output": "14"}]})
    turn: Final = _answered_turn({"content": "954"}, turn_input=stored["input"])

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        session: Final = await _history_from_stored_turns((turn,), "resp_signed")

    assert message_field(session["messages"][0], "tool_call_id") == "call_1"
    assert not [record for record in caplog.records if "resp_signed" in record.getMessage()]


@pytest.mark.parametrize("place", ["response", "input"])
@pytest.mark.asyncio
async def test_a_turn_whose_stored_tool_call_lost_its_signature_to_the_cut_says_so(
    place: str, caplog: pytest.LogCaptureFixture
):
    signed_id: Final = f"call_1{THOUGHT_SIGNATURE_SEPARATOR}{_LONG_SIGNATURE}"
    function: Final = {"name": "get_weather", "arguments": "{}"}
    asked: Final = _stored_cut({"tool_calls": [{"id": signed_id, "type": "function", "function": function}]})
    resent: Final = _stored_cut({"input": [{"type": "function_call", "call_id": signed_id, **function}]})
    turn: Final = (
        _answered_turn({"content": None, **asked})
        if place == "response"
        else _answered_turn({"content": "954"}, turn_input=resent["input"])
    )

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        session: Final = await _history_from_stored_turns((turn,), "resp_signed")

    calls: Final = [call for message in session["messages"] for call in message_field(message, "tool_calls") or ()]
    assert [message_field(call, "id") for call in calls] == ["call_1"]
    assert [record.levelname for record in caplog.records if "resp_signed" in record.getMessage()] == ["WARNING"]


@pytest.mark.asyncio
async def test_a_tool_call_stored_with_a_cut_thought_signature_replays_unsigned():
    call: Final = _stored_cut(
        {
            "id": f"call_1{THOUGHT_SIGNATURE_SEPARATOR}{_LONG_SIGNATURE}",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"},
            "provider_specific_fields": {"thought_signature": _LONG_SIGNATURE},
        }
    )

    session: Final = await _history_from_stored_turns(
        (_answered_turn({"content": None, "tool_calls": [call]}),), "resp_signed"
    )

    answer: Final = session["messages"][-1]
    assert _tool_call_ids(answer) == ("call_1",)
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD not in json.dumps(answer, default=lambda value: value.model_dump())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider"),
    [("claude-sonnet-5-5", "anthropic"), ("gemini-3.8-flash", "gemini"), ("house-model", "hosted_vllm")],
)
async def test_a_custom_tool_call_resent_in_a_stored_turn_is_made_once_on_the_turn_after(
    model: str, provider: str
) -> None:
    patch_text: Final = "*** Begin Patch " * 250
    asked: Final = _stored_cut(
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "apply_patch", "arguments": json.dumps({"content": patch_text})},
        }
    )
    resent: Final = _stored_cut(
        {
            "input": [
                {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": patch_text},
                {"type": "custom_tool_call_output", "call_id": "call_1", "output": "Patched."},
            ]
        }
    )
    stored_turns: Final = (
        {**_answered_turn({"content": None, "tool_calls": [asked]}), "request_id": "resp_asked"},
        _answered_turn({"content": "Done."}, turn_input=resent["input"]),
    )

    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return await _history_from_stored_turns(stored_turns, previous_response_id)

    request: Final = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
        previous_response_id="resp_signed",
        litellm_completion_request={
            "model": model,
            "custom_llm_provider": provider,
            "messages": [{"role": "user", "content": "Thanks."}],
        },
        instructions=None,
        session_lookup=session_lookup,
    )

    roles: Final = [message_field(message, "role") for message in request["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant", "user"]
    assert [
        (message_field(call, "id"), message_field(message_field(call, "function"), "arguments"))
        for call in message_field(request["messages"][1], "tool_calls")
    ] == [("call_1", asked["function"]["arguments"])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signature, replayed",
    [
        pytest.param("Eq0BCkYI==", True, id="whole-reasoning-item"),
        pytest.param(_LONG_SIGNATURE, False, id="cut-reasoning-item"),
    ],
)
async def test_reasoning_a_client_sent_back_in_a_stored_request_replays_only_when_stored_whole(
    signature: str, replayed: bool
):
    sent_block: Final = {**_WHOLE_THINKING_BLOCK, "signature": signature}
    sent_input: Final = _stored_cut(
        {
            "input": [
                {"role": "user", "content": "Count the triples."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps([sent_block])},
                {"role": "assistant", "content": "954"},
                {"role": "user", "content": "And now?"},
            ]
        }
    )["input"]

    session: Final = await _history_from_stored_turns((_answered_turn({"content": "955"}, sent_input),), "resp_signed")

    blocks: Final = [message_field(message, "thinking_blocks") for message in session["messages"]]
    assert [block for block in blocks if block] == ([[sent_block]] if replayed else [])
    assert [content for _, content in map(_role_and_content, session["messages"])][-1] == "955"


@pytest.mark.asyncio
async def test_message_history_replays_the_output_of_a_turn_a_native_responses_deployment_answered():
    session_id: Final = "0b6f3c1e-8f0a-4a52-9d55-3f7c2e9f4d10"
    request_id: Final = "resp_0b6f3c1e8f0a4a52"
    native_turn: Final = {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": session_id,
        "proxy_server_request": {"input": "My name is Ada.", "model": "native-responses"},
        "response": {
            "id": request_id,
            "object": "response",
            "status": "completed",
            "output": [
                {"type": "mcp_tools_fetched", "tools": []},
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Hello, Ada.", "annotations": []}],
                },
            ],
        },
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[native_turn]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "My name is Ada."),
        ("assistant", [{"type": "text", "text": "Hello, Ada."}]),
    ]


GEMINI_URL_PATTERN: Final = r"https://generativelanguage\.googleapis\.com/v1[a-z]*/models/gemini-3\.5-flash:.*"


def _gemini_answer() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Sunny"}]}, "finishReason": "STOP", "index": 0}
            ],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1, "totalTokenCount": 10},
        },
    )


def _gemini_response_id(request_id: str) -> str:
    return ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id=request_id
    )


def _turn_stored_redacted(request_id: str, prompt: str) -> dict[str, object]:
    with patch(
        "litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs",
        return_value=True,
    ):
        stored_request: Final = json.loads(
            _get_proxy_server_request_for_spend_logs_payload(
                metadata={},
                litellm_params={"proxy_server_request": {"body": {"model": "gemini-bridge", "input": prompt}}},
                kwargs={"standard_callback_dynamic_params": {"turn_off_message_logging": True}},
            )
        )
    return {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": "redacted-session",
        "proxy_server_request": stored_request,
        "response": _chat_completion_response(request_id, REDACTED_BY_LITELLM),
    }


def _turn_stored_in_full(request_id: str, turn_input: list[dict[str, str]], answer: str) -> dict[str, object]:
    return {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": "redacted-session",
        "proxy_server_request": {"model": "gemini-bridge", "input": turn_input},
        "response": _chat_completion_response(request_id, answer),
    }


_CODE_WORD_TURN: Final = [{"role": "user", "content": "My code word is PLUM-42. Reply with OK only."}]


@pytest.mark.parametrize("redacted_turn", [0, 1], ids=["earlier_turn", "referenced_turn"])
async def test_previous_response_refuses_to_replay_turns_stored_redacted(
    redacted_turn: int, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request_ids: Final = ("chatcmpl-turn-1", "chatcmpl-turn-2")
    stored: Final = _SpendLogTable(
        tuple(
            _turn_stored_redacted(request_id, "My code word is PLUM-42.")
            if index == redacted_turn
            else _turn_stored_in_full(request_id, _CODE_WORD_TURN, "OK")
            for index, request_id in enumerate(request_ids)
        )
    )
    previous_response_id: Final = _gemini_response_id(request_ids[1])

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError) as refusal:
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input="What is my code word?",
                previous_response_id=previous_response_id,
                api_key="test-gemini-key",
            )

    assert not route.called
    assert (refusal.value.param, refusal.value.code) == ("previous_response_id", "previous_response_not_found")
    assert previous_response_id in refusal.value.message


_CODE_WORD_LOOKUP: Final = {"type": "function_call", "call_id": "call_code_word", "name": "read_code_word", "arguments": "{}"}
_CODE_WORD_RESULT: Final = {"type": "function_call_output", "call_id": "call_code_word", "output": "PLUM-42"}


@pytest.mark.parametrize(
    "follow_up_input",
    [
        [{"role": "assistant", "content": "OK"}, {"role": "user", "content": "What is my code word?"}],
        [_CODE_WORD_LOOKUP, _CODE_WORD_RESULT],
        [_CODE_WORD_RESULT],
    ],
    ids=["last_reply_only", "tool_call_and_output", "tool_output_only"],
)
async def test_previous_response_on_turns_stored_redacted_refuses_input_that_resends_only_part_of_the_conversation(
    follow_up_input: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed") as refusal:
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=follow_up_input,
                previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
                api_key="test-gemini-key",
            )

    assert not route.called
    assert refusal.value.param == "previous_response_id"


@pytest.mark.parametrize(
    "resent_history",
    [
        [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "What is my code word?"}],
        [{"role": "user", "content": "Look up my code word."}, _CODE_WORD_LOOKUP, _CODE_WORD_RESULT],
    ],
    ids=["assistant_reply", "tool_call"],
)
async def test_previous_response_on_turns_stored_redacted_answers_from_the_history_resent_in_input(
    resent_history: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=resent_history,
            previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


_TOKYO_REPLY: Final = [{"role": "assistant", "content": "Day 1: Asakusa."}]
_CODE_WORD_QUESTION: Final = [{"role": "user", "content": "What is my code word?"}]
_FEW_SHOT_INPUT: Final = [{"role": "user", "content": "Plan a Tokyo trip."}, *_TOKYO_REPLY, *_CODE_WORD_QUESTION]
_TWO_TURNS: Final = ("chatcmpl-turn-1", "chatcmpl-turn-2")


def _two_turns_with_redacted(*redacted_turns: int) -> _SpendLogTable:
    return _SpendLogTable(
        tuple(
            _turn_stored_redacted(request_id, "My code word is PLUM-42.")
            if index in redacted_turns
            else _turn_stored_in_full(request_id, _CODE_WORD_TURN, "OK")
            for index, request_id in enumerate(_TWO_TURNS)
        )
    )


@pytest.mark.parametrize("redacted_turns", [(1,), (0, 1)], ids=["later_turn", "both_turns"])
async def test_previous_response_on_turns_stored_redacted_refuses_input_with_fewer_replies_than_the_stored_turns(
    redacted_turns: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _two_turns_with_redacted(*redacted_turns)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=_FEW_SHOT_INPUT,
                previous_response_id=_gemini_response_id(_TWO_TURNS[1]),
                api_key="test-gemini-key",
            )

    assert not route.called


async def test_previous_response_on_turns_stored_redacted_refuses_one_reply_split_by_a_hosted_tool_search(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _two_turns_with_redacted(0, 1)
    hosted_search: Final = {"call_id": "search_1", "execution": "server", "status": "completed"}
    one_reply_with_a_hosted_search: Final = [
        {"role": "user", "content": "Look up my code word."},
        {"role": "assistant", "content": "Searching."},
        {"type": "tool_search_call", "id": "tsc_1", **hosted_search},
        {"type": "tool_search_output", "id": "tso_1", **hosted_search},
        _CODE_WORD_LOOKUP,
        _CODE_WORD_RESULT,
    ]

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=one_reply_with_a_hosted_search,
                previous_response_id=_gemini_response_id(_TWO_TURNS[1]),
                api_key="test-gemini-key",
            )

    assert not route.called


async def test_previous_response_on_turns_stored_redacted_answers_two_replies_split_by_a_client_tool_search(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _two_turns_with_redacted(0, 1)
    client_search: Final = {"call_id": "search_1", "execution": "client", "status": "completed"}
    two_replies_around_a_client_search: Final = [
        {"role": "user", "content": "My code word is PLUM-42. Search my notes, then reply with OK only."},
        {"role": "assistant", "content": "Searching."},
        {"type": "tool_search_call", "id": "tsc_1", **client_search},
        {"type": "tool_search_output", "id": "tso_1", **client_search},
        {"role": "assistant", "content": "OK"},
        *_CODE_WORD_QUESTION,
    ]

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=two_replies_around_a_client_search,
            previous_response_id=_gemini_response_id(_TWO_TURNS[1]),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_previous_response_on_two_turns_stored_redacted_answers_from_both_turns_resent_in_input(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _two_turns_with_redacted(0, 1)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=[*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT],
            previous_response_id=_gemini_response_id(_TWO_TURNS[1]),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


def _stored_resend_after(first_turn: Mapping[str, object]) -> _SpendLogTable:
    resent_conversation: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:1]]
    return _SpendLogTable(
        (dict(first_turn), _turn_stored_in_full(_TWO_TURNS[1], resent_conversation, "Day 1: Asakusa."))
    )


async def test_previous_response_replays_from_a_stored_turn_that_resent_the_conversation_over_redacted_turns(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _stored_resend_after(_turn_stored_redacted(_TWO_TURNS[0], "My code word is PLUM-42."))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=_gemini_response_id(_TWO_TURNS[1]),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_previous_response_keeps_replaying_full_turns_before_a_stored_resend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _stored_resend_after(_turn_stored_in_full(_TWO_TURNS[0], _CODE_WORD_TURN, "Noted, PLUM-42."))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=_gemini_response_id(_TWO_TURNS[1]),
            api_key="test-gemini-key",
        )

    assert "Noted, PLUM-42." in route.calls.last.request.content.decode()


async def test_previous_response_keeps_earlier_developer_messages_when_replaying_from_a_stored_resend(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request_ids: Final = (*_TWO_TURNS, "chatcmpl-turn-3")
    developer_message: Final = {"role": "developer", "content": "Answer in French."}
    resent_conversation: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:2]]
    stored: Final = _SpendLogTable(
        (
            _turn_stored_in_full(request_ids[0], [developer_message, *_CODE_WORD_TURN], "OK"),
            _turn_stored_redacted(request_ids[1], "Plan a Tokyo trip."),
            _turn_stored_in_full(request_ids[2], [*resent_conversation, *_CODE_WORD_QUESTION], "PLUM-42"),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="Thanks.",
            previous_response_id=_gemini_response_id(request_ids[2]),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "Answer in French." in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


_RESENT_CONVERSATION: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:1]]
_RESEND_OF_THE_LAST_TWO_EXCHANGES: Final = [
    *_FEW_SHOT_INPUT[:2],
    {"role": "user", "content": "What should I pack?"},
    {"role": "assistant", "content": "An umbrella."},
    {"role": "user", "content": "Thanks."},
]
_REDACTED_TURN_AFTER_A_RESEND: Final = "chatcmpl-turn-3"


def _redacted_turn_after_a_stored_resend(earlier_redacted_turns: int) -> _SpendLogTable:
    return _SpendLogTable(
        (
            *(
                _turn_stored_redacted(f"chatcmpl-turn-0-{index}", "My code word is PLUM-42.")
                for index in range(earlier_redacted_turns)
            ),
            _turn_stored_in_full("chatcmpl-turn-2", _RESENT_CONVERSATION, "Day 1: Asakusa."),
            _turn_stored_redacted(_REDACTED_TURN_AFTER_A_RESEND, "What should I pack?"),
        )
    )


@pytest.mark.parametrize("earlier_redacted_turns", [1, 0], ids=["after_redacted_turns", "as_the_first_turn"])
async def test_previous_response_refuses_a_resend_that_drops_exchanges_a_stored_turn_resent(
    earlier_redacted_turns: int, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _redacted_turn_after_a_stored_resend(earlier_redacted_turns)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=_RESEND_OF_THE_LAST_TWO_EXCHANGES,
                previous_response_id=_gemini_response_id(_REDACTED_TURN_AFTER_A_RESEND),
                api_key="test-gemini-key",
            )

    assert not route.called


async def test_previous_response_answers_from_a_resend_holding_the_exchanges_a_stored_turn_resent(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _redacted_turn_after_a_stored_resend(1)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=[*_RESENT_CONVERSATION, *_RESEND_OF_THE_LAST_TWO_EXCHANGES[1:]],
            previous_response_id=_gemini_response_id(_REDACTED_TURN_AFTER_A_RESEND),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_previous_response_refusal_is_not_rerun_for_num_retries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))
    lookups: Final = AsyncMock(side_effect=stored.query_raw)

    async def refused_follow_up(num_retries: int) -> None:
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input="What is my code word?",
                previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
                api_key="test-gemini-key",
                num_retries=num_retries,
            )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=SimpleNamespace(query_raw=lookups))),
        respx.mock,
    ):
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await refused_follow_up(num_retries=0)
        lookups_for_one_try: Final = lookups.await_count
        await refused_follow_up(num_retries=2)

    assert not route.called
    assert lookups.await_count == 2 * lookups_for_one_try


_OPENAI_RESPONSES_URL: Final = "https://api.openai.com/v1/responses"


async def test_previous_response_refusal_does_not_fall_back_to_another_model_group(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "bridged", "litellm_params": {"model": "gemini/gemini-3.5-flash", "api_key": "test-key"}},
            {"model_name": "native", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "test-key"}},
        ],
        fallbacks=[{"bridged": ["native"]}],
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        bridged_route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        native_route: Final = respx.post(_OPENAI_RESPONSES_URL).mock(
            return_value=httpx.Response(
                400, json={"error": {"message": "Invalid previous_response_id", "type": "invalid_request_error"}}
            )
        )
        with pytest.raises(litellm.BadRequestError) as refusal:
            await router.aresponses(
                model="bridged",
                input="What is my code word?",
                previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
            )

    assert not bridged_route.called
    assert not native_route.called
    assert (refusal.value.param, refusal.value.code) == ("previous_response_id", "previous_response_not_found")


async def test_previous_response_refusal_is_not_retried_under_a_bad_request_retry_policy(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))
    lookups: Final = AsyncMock(side_effect=stored.query_raw)
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "bridged", "litellm_params": {"model": "gemini/gemini-3.5-flash", "api_key": "test-key"}},
        ],
        num_retries=3,
        retry_policy=RetryPolicy(BadRequestErrorRetries=2),
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=SimpleNamespace(query_raw=lookups))):
        with respx.mock:
            bridged_route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
            with pytest.raises(litellm.BadRequestError) as refusal:
                await router.aresponses(
                    model="bridged",
                    input="What is my code word?",
                    previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
                )

    assert not bridged_route.called
    assert refusal.value.param == "previous_response_id"
    assert lookups.await_count == 1


async def test_previous_response_refusal_on_a_fallback_hop_ends_the_fallbacks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))
    last_base: Final = "https://last-fallback.example/v1"
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "native", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "test-key"}},
            {"model_name": "bridged", "litellm_params": {"model": "gemini/gemini-3.5-flash", "api_key": "test-key"}},
            {
                "model_name": "last",
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "test-key", "api_base": last_base},
            },
        ],
        fallbacks=[{"native": ["bridged", "last"]}],
        num_retries=0,
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        respx.post(_OPENAI_RESPONSES_URL).mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream down", "type": "server_error"}})
        )
        last_route: Final = respx.post(f"{last_base}/responses").mock(
            return_value=httpx.Response(
                400, json={"error": {"message": "Invalid previous_response_id", "type": "invalid_request_error"}}
            )
        )
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await router.aresponses(
                model="native",
                input="What is my code word?",
                previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
            )

    assert not last_route.called


async def test_previous_response_refusal_on_a_fallback_hop_hands_a_response_a_provider_holds_to_the_next_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("resp_turn_1", "My code word is PLUM-42."),))
    last_base: Final = "https://last-fallback.example/v1"
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "native", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "test-key"}},
            {"model_name": "bridged", "litellm_params": {"model": "gemini/gemini-3.5-flash", "api_key": "test-key"}},
            {
                "model_name": "last",
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "test-key", "api_base": last_base},
            },
        ],
        fallbacks=[{"native": ["bridged", "last"]}],
        num_retries=0,
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        respx.post(_OPENAI_RESPONSES_URL).mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream down", "type": "server_error"}})
        )
        last_route: Final = respx.post(f"{last_base}/responses").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "resp_turn_2",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": "gpt-5.6",
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "PLUM-42", "annotations": []}],
                        }
                    ],
                    "usage": {"input_tokens": 9, "output_tokens": 1, "total_tokens": 10},
                },
            )
        )
        response: Final = await router.aresponses(
            model="native",
            input="What is my code word?",
            previous_response_id=ResponsesAPIRequestUtils._build_responses_api_response_id(
                custom_llm_provider="openai", model_id=None, response_id="resp_turn_1"
            ),
        )
        sent_to_last: Final = json.loads(last_route.calls.last.request.content)

    assert sent_to_last["previous_response_id"] == "resp_turn_1"
    assert response.output[0].content[0].text == "PLUM-42"


async def test_previous_response_refusal_does_not_cool_down_the_deployment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _SpendLogTable((_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."),))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "bridged",
                "litellm_params": {"model": "gemini/gemini-3.5-flash", "api_key": "test-key"},
                "model_info": {"allowed_fails_policy": {"BadRequestErrorAllowedFails": 0}},
            },
            {"model_name": "native", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "test-key"}},
        ],
        fallbacks=[{"bridged": ["native"]}],
        cooldown_time=60,
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        bridged_route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        native_route: Final = respx.post(_OPENAI_RESPONSES_URL).mock(
            return_value=httpx.Response(500, json={"error": {"message": "unexpected fallback"}})
        )
        for _ in range(2):
            with pytest.raises(litellm.BadRequestError):
                await router.aresponses(
                    model="bridged",
                    input="What is my code word?",
                    previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
                )
        await router.aresponses(model="bridged", input="Plan a Tokyo trip.")

    assert bridged_route.call_count == 1
    assert not native_route.called


async def test_previous_response_replays_a_turn_whose_own_messages_field_holds_the_redaction_marker(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    turn_with_marker_field: Final = {
        **_turn_stored_in_full("chatcmpl-turn-1", _CODE_WORD_TURN, "OK"),
        "proxy_server_request": {
            "model": "gemini-bridge",
            "input": _CODE_WORD_TURN,
            "messages": [{"role": "user", "content": REDACTED_BY_LITELLM}],
        },
    }
    stored: Final = _SpendLogTable((turn_with_marker_field,))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=_gemini_response_id("chatcmpl-turn-1"),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body


LONG_NAMESPACE_TOOL: Final = {
    "type": "namespace",
    "name": "mcp__codex_apps__codex_document_control",
    "description": "Docs tools",
    "tools": [
        {
            "type": "function",
            "name": "_get_document_tool_schemas",
            "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}},
        }
    ],
}
LONG_MEMBER_FULL_NAME: Final = "mcp__codex_apps__codex_document_control___get_document_tool_schemas"


def _additional_tools_item(tool: Mapping[str, object]) -> dict[str, object]:
    return {"type": "additional_tools", "id": "at_1", "role": "developer", "tools": [tool]}


SentTools = tuple[list[Mapping[str, object]], list[Mapping[str, object]]]


def _sent_as_tools(tool: Mapping[str, object]) -> SentTools:
    return [tool], []


def _sent_in_additional_tools(tool: Mapping[str, object]) -> SentTools:
    return [], [_additional_tools_item(tool)]


SENT_TOOL_PLACEMENTS: Final = pytest.mark.parametrize(
    "placement", [_sent_as_tools, _sent_in_additional_tools], ids=["tools", "additional_tools"]
)


def _stored_long_member_call_turn(
    response_id: str,
    placement: Callable[[Mapping[str, object]], SentTools],
    earlier_input: tuple[Mapping[str, object], ...] = (),
) -> dict[str, object]:
    tools, input_items = placement(LONG_NAMESPACE_TOOL)
    return {
        "request_id": response_id,
        "call_type": "aresponses",
        "session_id": "long-member-session",
        "proxy_server_request": {
            "input": [*input_items, *earlier_input, {"role": "user", "content": "Fetch document N-42"}],
            "model": "gemini-flash",
            "tools": tools,
        },
        "response": {
            "id": "chatcmpl-long-member",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": LONG_MEMBER_FULL_NAME, "arguments": '{"doc_id": "N-42"}'},
                            }
                        ],
                    },
                }
            ],
        },
    }


def _long_member_response_id() -> str:
    return ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id="chatcmpl-long-member"
    )


async def _names_sent_to_gemini(
    stored_turn: Mapping[str, object],
    response_id: str,
    tools: list[Mapping[str, object]],
    request_input: list[Mapping[str, object]],
) -> tuple[list[str], list[str], list[str]]:
    fake_prisma_client: Final = _FakePrismaClient(results=[[stored_turn]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=request_input,
            previous_response_id=response_id,
            tools=tools,
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    declared: Final = [
        declaration["name"]
        for declaration in chain.from_iterable(tool["function_declarations"] for tool in sent_body["tools"])
    ]
    parts: Final = list(chain.from_iterable(turn["parts"] for turn in sent_body["contents"]))
    called: Final = [part["function_call"]["name"] for part in parts if "function_call" in part]
    answered: Final = [part["function_response"]["name"] for part in parts if "function_response" in part]
    return declared, called, answered


async def _sent_tool_names(
    stored_turn: Mapping[str, object], response_id: str, placement: Callable[[Mapping[str, object]], SentTools]
) -> tuple[list[str], list[str], list[str]]:
    tools, input_items = placement(LONG_NAMESPACE_TOOL)
    return await _names_sent_to_gemini(
        stored_turn,
        response_id,
        tools,
        [*input_items, {"type": "function_call_output", "call_id": "call_1", "output": "schema for N-42"}],
    )


async def _answer_the_long_member_call(
    stored_turn: Mapping[str, object], response_id: str, placement: Callable[[Mapping[str, object]], SentTools]
) -> None:
    declared, called, answered = await _sent_tool_names(stored_turn, response_id, placement)
    assert declared == called == answered == [truncate_tool_name(LONG_MEMBER_FULL_NAME)]


@SENT_TOOL_PLACEMENTS
async def test_previous_response_replays_a_long_member_call_under_the_name_the_provider_was_sent(
    monkeypatch: pytest.MonkeyPatch, placement: Callable[[Mapping[str, object]], SentTools]
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _long_member_response_id()

    await _answer_the_long_member_call(_stored_long_member_call_turn(response_id, placement), response_id, placement)


JOINED_MEMBER_CALL_REPLAY: Final = (
    {"type": "function_call", "call_id": "call_0", "name": LONG_MEMBER_FULL_NAME, "arguments": '{"doc_id": "N-41"}'},
    {"type": "function_call_output", "call_id": "call_0", "output": "schema for N-41"},
)


@SENT_TOOL_PLACEMENTS
async def test_previous_response_replays_a_stored_input_call_under_the_name_the_provider_was_sent(
    monkeypatch: pytest.MonkeyPatch, placement: Callable[[Mapping[str, object]], SentTools]
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _long_member_response_id()
    stored_turn: Final = _stored_long_member_call_turn(response_id, placement, JOINED_MEMBER_CALL_REPLAY)

    declared, called, answered = await _sent_tool_names(stored_turn, response_id, placement)

    sent_name: Final = truncate_tool_name(LONG_MEMBER_FULL_NAME)
    assert declared == [sent_name]
    assert called == answered == [sent_name, sent_name]


TRUNCATED_ROW: Final = json.dumps({LITELLM_TRUNCATED_PAYLOAD_FIELD: True})
STORED_ROWS: Final = (
    pytest.param(TRUNCATED_ROW, id="truncated_row"),
    pytest.param("{}", id="prompts_not_stored"),
)


def _kept_in_cold_storage(
    stored_turn: Mapping[str, object],
    stored_request: str = TRUNCATED_ROW,
    object_key: str = "cold/long-member-turn.json",
) -> dict[str, object]:
    return {
        **stored_turn,
        "metadata": json.dumps({"cold_storage_object_key": object_key}),
        "proxy_server_request": stored_request,
    }


def _cold_storage_object(
    declared_name: str, earlier_input: tuple[Mapping[str, object], ...] = ()
) -> dict[str, object]:
    return {
        "messages": [*earlier_input, {"role": "user", "content": "Fetch document N-42"}],
        "model_parameters": {
            "tools": [{"type": "function", "function": {"name": declared_name, "parameters": {"type": "object"}}}]
        },
    }


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_refuses_to_replay_a_redacted_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _SpendLogTable(
        (_kept_in_cold_storage(_turn_stored_redacted("chatcmpl-turn-1", "My code word is PLUM-42."), stored_request),)
    )

    with (
        patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage,
        patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)),
        respx.mock,
    ):
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=dict(redacted_standard_logging_payload({"messages": _CODE_WORD_TURN}))
        )
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input="What is my code word?",
                previous_response_id=response_id,
                api_key="test-gemini-key",
            )

    assert not route.called


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_replays_from_a_resend_kept_in_cold_storage_over_a_redacted_turn(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    request_ids: Final = (*_TWO_TURNS, "chatcmpl-turn-3")
    developer_message: Final = {"role": "developer", "content": "Answer in French."}
    resent_conversation: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:2]]
    cold_objects: Final = MappingProxyType(
        {
            "cold/turn-1.json": {"messages": [developer_message, {"role": "user", "content": "Hi."}]},
            "cold/turn-2.json": dict(redacted_standard_logging_payload({"messages": _FEW_SHOT_INPUT[:1]})),
            "cold/turn-3.json": {"messages": [*resent_conversation, *_CODE_WORD_QUESTION]},
        }
    )
    stored: Final = _SpendLogTable(
        (
            _kept_in_cold_storage(_turn_stored_in_full(request_ids[0], [], "Bonjour."), stored_request, "cold/turn-1.json"),
            _kept_in_cold_storage(
                _turn_stored_redacted(request_ids[1], "Plan a Tokyo trip."), stored_request, "cold/turn-2.json"
            ),
            _kept_in_cold_storage(_turn_stored_in_full(request_ids[2], [], "PLUM-42"), stored_request, "cold/turn-3.json"),
        )
    )

    with (
        patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage,
        patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)),
        respx.mock,
    ):
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            side_effect=lambda object_key: cold_objects[object_key]
        )
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="Thanks.",
            previous_response_id=_gemini_response_id(request_ids[2]),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42. Reply with OK only." in sent_body
    assert "Answer in French." in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_replays_a_long_member_call_from_a_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = _long_member_response_id()

    with patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage:
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(truncate_tool_name(LONG_MEMBER_FULL_NAME))
        )
        await _answer_the_long_member_call(
            _kept_in_cold_storage(_stored_long_member_call_turn(response_id, _sent_as_tools), stored_request),
            response_id,
            _sent_as_tools,
        )


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_replays_a_stored_input_call_from_a_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = _long_member_response_id()
    sent_name: Final = truncate_tool_name(LONG_MEMBER_FULL_NAME)

    with patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage:
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(sent_name, JOINED_MEMBER_CALL_REPLAY)
        )
        declared, called, answered = await _sent_tool_names(
            _kept_in_cold_storage(_stored_long_member_call_turn(response_id, _sent_as_tools), stored_request),
            response_id,
            _sent_as_tools,
        )

    assert declared == [sent_name]
    assert called == answered == [sent_name, sent_name]


SELF_NAMED_NAMESPACE_TOOL: Final = {
    "type": "namespace",
    "name": "lookup_document",
    "description": "Document lookup",
    "tools": [{"type": "function", "name": "lookup_document", "parameters": {"type": "object"}}],
}
SELF_NAMED_MEMBER_CALL_REPLAY: Final = (
    {
        "type": "function_call",
        "call_id": "call_0",
        "name": "lookup_document",
        "namespace": "lookup_document",
        "arguments": '{"doc_id": "N-41"}',
    },
    {"type": "function_call_output", "call_id": "call_0", "output": "document N-41"},
)


async def test_previous_response_replays_a_stored_self_named_member_call_from_a_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id="chatcmpl-self-named-cold"
    )
    stored_turn: Final = _kept_in_cold_storage(
        {
            "request_id": response_id,
            "call_type": "aresponses",
            "session_id": "self-named-cold-session",
            "response": {
                "id": "chatcmpl-self-named-cold",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Document N-41 is a lease."},
                    }
                ],
            },
        }
    )
    sent_name: Final = chat_member_name("lookup_document", "lookup_document")

    with patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage:
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(sent_name, SELF_NAMED_MEMBER_CALL_REPLAY)
        )
        declared, called, answered = await _names_sent_to_gemini(
            stored_turn, response_id, [SELF_NAMED_NAMESPACE_TOOL], [{"role": "user", "content": "Summarize it"}]
        )

    assert sent_name in declared
    assert called == answered == [sent_name]


LONG_FUNCTION: Final = "lookup_" + "document_tool_schema_" * 4


@pytest.mark.parametrize(
    "cold_object",
    [
        pytest.param(_cold_storage_object(LONG_FUNCTION), id="sent_in_full"),
        pytest.param({"messages": [{"role": "user", "content": "Fetch document N-42"}]}, id="no_tools_recorded"),
    ],
)
def test_cold_storage_turn_keeps_a_long_call_name_its_provider_was_not_sent_shortened(
    cold_object: dict[str, object],
):
    assert _replayed_call_names(_kept_in_cold_storage(_long_function_call_turn()), cold_object) == [LONG_FUNCTION]


def _long_function_call_turn() -> dict[str, object]:
    return {
        "request_id": "long-function-turn",
        "call_type": "aresponses",
        "session_id": "long-function-session",
        "response": {
            "id": "chatcmpl-long-function",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": LONG_FUNCTION, "arguments": '{"doc_id": "N-42"}'},
                            }
                        ],
                    },
                }
            ],
        },
    }


def _replayed_call_names(stored_turn: Mapping[str, object], stored_request: Mapping[str, object]) -> list[str]:
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        stored_turn, stored_request, []
    )
    replayed: Final = history[-1]
    assert isinstance(replayed, Message)
    assert len(LONG_FUNCTION) > 64
    return [str(tool_call.function.name) for tool_call in replayed.tool_calls or []]


def test_cold_storage_turn_replays_a_long_call_under_the_shortened_name_its_provider_was_sent():
    stored_turn: Final = _kept_in_cold_storage(_long_function_call_turn())

    assert _replayed_call_names(stored_turn, _cold_storage_object(truncate_tool_name(LONG_FUNCTION))) == [
        truncate_tool_name(LONG_FUNCTION)
    ]


async def test_cold_storage_resend_over_a_redacted_turn_replays_a_long_call_under_the_shortened_name(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    developer_message: Final = {"role": "developer", "content": "Answer in French."}
    resent_conversation: Final = (*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:2])
    stored: Final = _SpendLogTable(
        (
            _turn_stored_in_full(_TWO_TURNS[0], [developer_message], "Bonjour."),
            _turn_stored_redacted(_TWO_TURNS[1], "Plan a Tokyo trip."),
            _kept_in_cold_storage({**_long_function_call_turn(), "session_id": "redacted-session"}),
        )
    )

    with (
        patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage,
        patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)),
    ):
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(truncate_tool_name(LONG_FUNCTION), resent_conversation)
        )
        session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "long-function-turn"
        )
    replayed: Final = session["messages"][-1]

    assert session["messages"][0] == developer_message
    assert isinstance(replayed, Message)
    assert [str(tool_call.function.name) for tool_call in replayed.tool_calls or []] == [
        truncate_tool_name(LONG_FUNCTION)
    ]


@pytest.mark.parametrize(
    "stored_request",
    [
        pytest.param(
            {
                "model": "gemini-flash",
                "input": [{"role": "user", "content": "Fetch document N-42"}],
                "tools": [{"type": "function", "name": LONG_FUNCTION, "parameters": {"type": "object"}}],
            },
            id="responses_request",
        ),
        pytest.param(
            {
                "model": "gemini-flash",
                "input": [{"role": "user", "content": "Fetch document N-42"}],
                LITELLM_TRUNCATED_PAYLOAD_FIELD: True,
            },
            id="truncated_responses_request_without_cold_storage",
        ),
        pytest.param({"messages": [{"role": "user", "content": "Fetch document N-42"}]}, id="messages_request"),
    ],
)
def test_hot_turn_keeps_its_stored_call_name_when_the_client_sent_model_parameters(
    stored_request: dict[str, object],
):
    request_with_client_model_parameters: Final = {
        **stored_request,
        "model_parameters": _cold_storage_object(truncate_tool_name(LONG_FUNCTION))["model_parameters"],
    }
    stored_turn: Final = {
        **_long_function_call_turn(),
        "metadata": json.dumps({"cold_storage_object_key": "cold/long-function-turn.json"}),
        "proxy_server_request": json.dumps(request_with_client_model_parameters),
    }

    assert _replayed_call_names(stored_turn, request_with_client_model_parameters) == [LONG_FUNCTION]
