import asyncio
import base64
import json
import sqlite3
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType, SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, patch

import pytest
import httpx
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient

import litellm
from litellm.constants import LITELLM_TRUNCATED_PAYLOAD_FIELD, PREVIOUS_RESPONSE_IDS_METADATA_KEY, REDACTED_BY_LITELLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.prompt_templates.factory import EMPTY_TEXT_PLACEHOLDER
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload
from litellm.litellm_core_utils.tool_fields import chat_member_name, truncate_tool_name
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.proxy._types import SpendLogsPayload
from litellm.proxy.spend_tracking.legacy_spend_log_rows import (
    _get_proxy_server_request_for_spend_logs_payload,
    _get_response_for_spend_logs_payload,
)
from litellm.responses.litellm_completion_transformation import session_handler
from litellm.responses.litellm_completion_transformation.session_handler import (
    ResponsesSessionHandler,
    StoredTurns,
    _normalize_redacted_tool_call_arguments,
)
from litellm.responses.litellm_completion_transformation.tool_search import CLIENT_TOOL_SEARCH_FUNCTION_NAME
from litellm.responses.litellm_completion_transformation.transformation import (
    ChatCompletionSession,
    LiteLLMCompletionResponsesConfig,
)
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import ResponsesAPIResponse, ResponsesAPIStreamingResponse
from litellm.types.utils import Message, StandardLoggingPayload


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
        mock_cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=full_proxy_request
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
        result1 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_request_with_truncated_pdf)
        assert result1 == True, "Should return True for proxy request with truncated PDF content"

        # Test case 2: Should return False for regular content
        result2 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_request_regular)
        assert result2 == False, "Should return False for regular proxy request without truncation"

        # Test case 3: Should return True for empty request
        result3 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_request_empty)
        assert result3 == True, "Should return True for empty proxy request"

        # Test case 4: Should return True for None request
        result4 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_request_none)
        assert result4 == True, "Should return True for None proxy request"

    # Test case 5: Should return False when cold storage is not configured
    with patch.object(litellm, "cold_storage_custom_logger", None):
        result5 = ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_request_with_truncated_pdf)
        assert result5 == False, "Should return False when cold storage is not configured, even with truncated content"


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

    with patch.object(ResponsesSessionHandler, "get_all_spend_logs_for_previous_response_id") as mock_get_spend_logs:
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
    """Serves the next queued result per history read; the referenced-row read peeks at it, dropping a miss."""

    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    async def query_raw(self, query, request_ids, *path):
        self.calls.append(tuple(request_ids))
        if "matching_session" in query:
            return list(self._results.pop(0)) if self._results else []
        queued = self._results[0] if self._results else []
        referenced = [row for row in queued if row.get("request_id") in request_ids]
        if not referenced and self._results:
            self._results.pop(0)
        return referenced


class _FakePrismaClient:
    def __init__(self, results):
        self.db = _FakePrismaDB(results)


def _spend_log(request_id: str, session_id: str, prompt: str, answer: str) -> dict[str, object]:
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

        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(request_id)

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
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(request_id)

    messages = result["messages"]
    assert [(message.get("role"), message.get("content")) for message in messages] == [
        ("user", "Remember this: my favorite color is chartreuse."),
        ("assistant", "OK"),
    ]
    assert result["litellm_session_id"] == session_id
    assert [call[0] for call in fake_prisma_client.db.calls] == [request_id, request_id, request_id]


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
@pytest.mark.parametrize("stored_as_json_text", [False, True])
async def test_message_history_skips_the_silent_model_copy_logged_under_the_same_session(stored_as_json_text: bool):
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    answered_request_id: Final = "resp_1111"
    silent_metadata: Final = {"is_silent_experiment": True}
    answered_turn: Final = {
        **_spend_log(answered_request_id, session_id, "Pick a number", "5287403"),
        "metadata": {},
    }
    silent_copy: Final = {
        **_spend_log("resp_2222", session_id, "Pick a number", "5938741"),
        "metadata": json.dumps(silent_metadata) if stored_as_json_text else silent_metadata,
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[silent_copy, answered_turn, silent_copy]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            answered_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Pick a number"),
        ("assistant", "5287403"),
    ]


@pytest.mark.asyncio
async def test_follow_up_to_a_cached_silent_model_answer_replays_that_answer():
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    silent_request_id: Final = "resp_2222"
    silent_copy: Final = {
        **_spend_log(silent_request_id, session_id, "Pick a number", "5938741"),
        "metadata": {"is_silent_experiment": True},
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[silent_copy]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            silent_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Pick a number"),
        ("assistant", "5938741"),
    ]


@pytest.mark.asyncio
async def test_follow_up_to_a_cached_silent_model_answer_replays_it_once_without_the_answer_it_mirrored():
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    silent_request_id: Final = "resp_2222"
    call_id: Final = "098baea2-2faa-4f26-8185-73059ee887cc"
    earlier_turn: Final = {**_spend_log("resp_0000", session_id, "Hello", "Hi"), "metadata": {}}
    answered_turn: Final = {**_spend_log("resp_1111", session_id, "Pick a number", "5287403"), "metadata": {}}
    silent_copy: Final = {
        **_spend_log(silent_request_id, session_id, "Pick a number", "5938741"),
        "metadata": {"is_silent_experiment": True},
    }
    for turn in (answered_turn, silent_copy):
        turn["proxy_server_request"] = {**turn["proxy_server_request"], "litellm_call_id": call_id}
    cache_hit: Final = {
        **_spend_log("resp_2222_cache_hit1798393296.1350234", session_id, "Pick a number", "5938741"),
        "metadata": {},
        "cache_hit": "True",
        "cache_key": "ca235665:2e5540de",
    }
    silent_copy["cache_key"] = cache_hit["cache_key"]
    fake_prisma_client: Final = _FakePrismaClient(results=[[earlier_turn, answered_turn, silent_copy, cache_hit]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            silent_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Hello"),
        ("assistant", "Hi"),
        ("user", "Pick a number"),
        ("assistant", "5938741"),
    ]


@pytest.mark.asyncio
async def test_follow_up_to_a_cached_silent_model_answer_replays_it_after_the_turns_sent_before_the_cache_hit():
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    silent_request_id: Final = "resp_2222"
    call_id: Final = "098baea2-2faa-4f26-8185-73059ee887cc"
    answered_turn: Final = {**_spend_log("resp_1111", session_id, "Pick a number", "5287403"), "metadata": {}}
    silent_copy: Final = {
        **_spend_log(silent_request_id, session_id, "Pick a number", "5938741"),
        "metadata": {"is_silent_experiment": True},
    }
    for turn in (answered_turn, silent_copy):
        turn["proxy_server_request"] = {**turn["proxy_server_request"], "litellm_call_id": call_id}
    another_question: Final = {**_spend_log("resp_3333", session_id, "Name an animal", "platypus"), "metadata": {}}
    cache_hit: Final = {
        **_spend_log("resp_2222_cache_hit1798393296.1350234", session_id, "Pick a number", "5938741"),
        "metadata": {},
        "cache_hit": "True",
        "cache_key": "ca235665:2e5540de",
    }
    silent_copy["cache_key"] = cache_hit["cache_key"]
    fake_prisma_client: Final = _FakePrismaClient(results=[[answered_turn, silent_copy, another_question, cache_hit]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            silent_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Name an animal"),
        ("assistant", "platypus"),
        ("user", "Pick a number"),
        ("assistant", "5938741"),
    ]
    assert result["previous_response_ids"] == ("resp_3333", silent_request_id)


@pytest.mark.asyncio
async def test_a_cache_hit_that_served_another_answer_under_the_same_key_leaves_the_silent_model_answer_in_place():
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    silent_request_id: Final = "resp_2222"
    cache_key: Final = "ca235665:2e5540de"
    silent_copy: Final = {
        **_spend_log(silent_request_id, session_id, "Pick a number", "5938741"),
        "metadata": {"is_silent_experiment": True},
        "cache_key": cache_key,
    }
    another_question: Final = {**_spend_log("resp_3333", session_id, "Name an animal", "platypus"), "metadata": {}}
    hit_on_a_refreshed_entry: Final = {
        **_spend_log("resp_4444_cache_hit1798393296.1350234", session_id, "Pick a number", "1112223"),
        "metadata": {},
        "cache_hit": "True",
        "cache_key": cache_key,
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[silent_copy, another_question, hit_on_a_refreshed_entry]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            silent_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Pick a number"),
        ("assistant", "5938741"),
        ("user", "Name an animal"),
        ("assistant", "platypus"),
    ]
    assert result["previous_response_ids"] == (silent_request_id, "resp_3333")


@pytest.mark.asyncio
async def test_a_cache_hit_after_a_follow_up_leaves_the_silent_model_answer_before_that_follow_up():
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    silent_request_id: Final = "resp_2222"
    follow_up_request_id: Final = "resp_3333"
    cache_key: Final = "ca235665:2e5540de"
    silent_copy: Final = {
        **_spend_log(silent_request_id, session_id, "Pick a number", "5938741"),
        "metadata": {"is_silent_experiment": True, PREVIOUS_RESPONSE_IDS_METADATA_KEY: []},
        "cache_key": cache_key,
    }
    follow_up: Final = {
        **_spend_log(follow_up_request_id, session_id, "Double it", "11877482"),
        "metadata": {PREVIOUS_RESPONSE_IDS_METADATA_KEY: [silent_request_id]},
    }
    later_cache_hit: Final = {
        **_spend_log("resp_2222_cache_hit1798393296.1350234", session_id, "Pick a number", "5938741"),
        "metadata": {PREVIOUS_RESPONSE_IDS_METADATA_KEY: []},
        "cache_hit": "True",
        "cache_key": cache_key,
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[silent_copy, follow_up, later_cache_hit]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            follow_up_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Pick a number"),
        ("assistant", "5938741"),
        ("user", "Double it"),
        ("assistant", "11877482"),
    ]


@pytest.mark.asyncio
async def test_later_turns_keep_the_cached_silent_model_answer_the_conversation_continued():
    session_id: Final = "0d0c6f1e-6a55-4f0b-8a3e-3b7f3a2a9c11"
    silent_request_id: Final = "resp_2222"
    follow_up_request_id: Final = "resp_3333"
    silent_copy: Final = {
        **_spend_log(silent_request_id, session_id, "Pick a number", "5938741"),
        "metadata": {"is_silent_experiment": True, PREVIOUS_RESPONSE_IDS_METADATA_KEY: []},
    }
    follow_up: Final = {
        **_spend_log(follow_up_request_id, session_id, "Double it", "11877482"),
        "metadata": {PREVIOUS_RESPONSE_IDS_METADATA_KEY: [silent_request_id]},
    }
    fake_prisma_client: Final = _FakePrismaClient(results=[[silent_copy, follow_up]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            follow_up_request_id
        )

    assert [(message.get("role"), message.get("content")) for message in result["messages"]] == [
        ("user", "Pick a number"),
        ("assistant", "5938741"),
        ("user", "Double it"),
        ("assistant", "11877482"),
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
    fake_prisma_client = _FakePrismaClient(results=[[_spend_log(request_id, "session-a", "Hello.", "Hi.")]])

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(encoded_response_id)

    assert len(fake_prisma_client.db.calls) == 2
    assert all(request_id in call for call in fake_prisma_client.db.calls)


class _StoredSpendLogs:
    def __init__(self, rows: tuple[dict, ...]) -> None:
        self.rows = rows
        self.lookups = 0

    async def query_raw(self, query: str, request_ids: Sequence[str]) -> list[dict]:
        self.lookups += 1
        sessions: Final = {row["session_id"] for row in self.rows if row["request_id"] in request_ids}
        return [row for row in self.rows if row["session_id"] in sessions]


@pytest.mark.asyncio
async def test_message_history_replays_a_bridged_mcp_turn_stored_under_the_client_response_id():
    client_response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="anthropic",
        model_id="e0f302a1412e78470ebb28cbed01fff5f88c0d331c667e9f2ba4b413c6fbd282",
        response_id="chatcmpl-mcp-final-round",
    )
    session_id: Final = "mcp-session"
    stored: Final = _StoredSpendLogs(
        (
            {
                "request_id": "list-tools-row",
                "call_type": "list_mcp_tools",
                "session_id": session_id,
                "proxy_server_request": {},
                "response": [{"name": "demo-echo"}],
            },
            {
                "request_id": client_response_id,
                "call_type": "aresponses",
                "session_id": session_id,
                "proxy_server_request": {"input": "Call echo with PING.", "model": "claude-bridge"},
                "response": {
                    "id": client_response_id,
                    "object": "response",
                    "output": [
                        {
                            "type": "reasoning",
                            "id": "rs_mcp-final-round",
                            "summary": [{"type": "summary_text", "text": "The echo tool returned PING."}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "PING", "annotations": []}],
                        },
                        *LiteLLM_Proxy_MCP_Handler.add_mcp_output_elements_to_response(
                            ResponsesAPIResponse(id=client_response_id, created_at=0, output=[]),
                            mcp_tools_fetched=[{"name": "demo-echo"}],
                            tool_results=[{"tool_name": "demo-echo", "result": "PING"}],
                        ).output,
                    ],
                },
            },
            {
                "request_id": "call-tool-row",
                "call_type": "call_mcp_tool",
                "session_id": session_id,
                "proxy_server_request": {"name": "echo", "arguments": {"value": "PING"}},
                "response": {"content": [{"type": "text", "text": "PING"}], "is_error": False},
            },
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        result = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            client_response_id
        )

    assert [(message.get("role"), _text_of(message.get("content"))) for message in result["messages"]] == [
        ("user", "Call echo with PING."),
        ("assistant", "PING"),
    ]
    assert result["messages"][-1].get("reasoning_content") == "The echo tool returned PING."
    assert result["litellm_session_id"] == session_id


def _text_of(content: object) -> object:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content


@pytest.mark.asyncio
async def test_session_lookup_does_not_retry_when_spend_logs_are_disabled(
    instant_session_lookup_retries: None,
):
    """
    A deployment that writes no spend logs has nothing to wait for, so the miss path keeps
    the single query it always had.
    """
    fake_prisma_client = _FakePrismaClient(results=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client),
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
    ):
        spend_logs = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(
            "chatcmpl-does-not-exist"
        )

    assert spend_logs == []
    assert len(fake_prisma_client.db.calls) == 1


def test_normalize_redacted_arguments_skips_custom_tool_calls():
    """Custom tool calls have no .function; the normalizer must skip them, not crash (session replay path)."""
    message = Message(
        content=None,
        tool_calls=[
            {"id": "call_c", "type": "custom", "custom": {"name": "run_code", "input": "print(1)"}},
            {
                "id": "call_f",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "redacted-by-litellm"},
            },
        ],
    )

    _normalize_redacted_tool_call_arguments(message)

    assert message.tool_calls[0].custom.input == "print(1)"
    assert message.tool_calls[1].function.arguments == "{}"


def test_stored_tool_call_without_arguments_is_replayed_as_an_empty_json_object():
    """A previous_response_id turn replays the stored assistant tool call to the provider."""
    message: Final = Message(
        content=None,
        tool_calls=[{"id": "call_f", "type": "function", "function": {"name": "list_files", "arguments": ""}}],
    )

    _normalize_redacted_tool_call_arguments(message)

    assert json.loads(message.tool_calls[0].function.arguments) == {}


def test_stored_custom_tool_call_without_input_is_replayed_with_its_content_wrapper():
    """The bridged schema of a custom tool requires content, and the cached copy of the same call carries it."""
    history: Final = []

    ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={
            "response": {
                "id": "chatcmpl-stored",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_patch",
                                    "type": "function",
                                    "function": {"name": "apply_patch", "arguments": ""},
                                },
                                {
                                    "id": "call_list",
                                    "type": "function",
                                    "function": {"name": "list_files", "arguments": ""},
                                },
                            ],
                        },
                    }
                ],
            }
        },
        proxy_server_request_dict={
            "input": "patch it",
            "tools": [
                {"type": "custom", "name": "apply_patch"},
                {"type": "function", "name": "list_files", "parameters": {"type": "object", "properties": {}}},
            ],
        },
        chat_completion_message_history=history,
    )

    replayed: Final = {
        tool_call.function.name: json.loads(tool_call.function.arguments) for tool_call in history[-1].tool_calls
    }
    assert replayed == {"apply_patch": {"content": ""}, "list_files": {}}


@pytest.mark.parametrize(
    ("tool_calls", "provider_specific_fields", "replays_thinking"),
    [
        pytest.param(None, None, False, id="text_answer"),
        pytest.param(
            [{"id": "toolu_1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}],
            None,
            True,
            id="client_tool_call",
        ),
        pytest.param(
            None,
            {
                "server_tool_calls": [
                    {
                        "id": "srvtoolu_1",
                        "type": "function",
                        "function": {"name": "bash_code_execution", "arguments": '{"command": "ls"}'},
                    }
                ]
            },
            True,
            id="server_tool_call",
        ),
    ],
)
def test_stored_multi_block_answer_replays_thinking_only_where_it_can_be_placed(
    tool_calls: list[dict[str, object]] | None,
    provider_specific_fields: dict[str, object] | None,
    replays_thinking: bool,
) -> None:
    _assert_stored_answer_replays(
        [{"type": "thinking", "thinking": "", "signature": f"sig-part-{part}"} for part in range(2)],
        tool_calls,
        provider_specific_fields,
        replays_thinking,
    )


def test_stored_text_answer_keeps_thinking_whose_place_in_the_text_was_recorded() -> None:
    _assert_stored_answer_replays(
        [
            {"type": "thinking", "thinking": "", "signature": "sig-part-0"},
            {"type": "thinking", "thinking": "", "signature": "sig-part-1", "text_offset": len("Part 1: no. ")},
        ],
        None,
        None,
        True,
    )


def _assert_stored_answer_replays(
    blocks: list[dict[str, object]],
    tool_calls: list[dict[str, object]] | None,
    provider_specific_fields: dict[str, object] | None,
    replays_thinking: bool,
) -> None:
    history: Final = []

    ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={
            "response": {
                "id": "chatcmpl-stored",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Part 1: no. Part 2: 97 x 103.",
                            "thinking_blocks": blocks,
                            "tool_calls": tool_calls,
                            "provider_specific_fields": provider_specific_fields,
                        },
                    }
                ],
            }
        },
        proxy_server_request_dict={"input": "Answer in two parts"},
        chat_completion_message_history=history,
    )

    assert history[-1].content == "Part 1: no. Part 2: 97 x 103."
    assert (history[-1].thinking_blocks or []) == (blocks if replays_thinking else [])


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

    with (
        patch.object(  # test-quality-ok: the handler has no DI seam for the spend-log fetch; every test in this file stubs this same boundary
            ResponsesSessionHandler,
            "get_all_spend_logs_for_previous_response_id",
            new_callable=AsyncMock,
        ) as mock_get_spend_logs
    ):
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


async def test_message_history_keeps_the_joined_name_of_a_stored_self_named_namespace_member() -> None:
    request_id: Final = "chatcmpl-self-named-namespace"
    responses_request_body: Final = {
        "model": "anthropic/claude-sonnet-4-5",
        "tools": [
            {
                "type": "namespace",
                "name": "search",
                "tools": [{"type": "function", "name": "search", "parameters": {"type": "object", "properties": {}}}],
            }
        ],
        "input": [
            {"role": "user", "content": "Search for the release notes."},
            {"type": "function_call", "call_id": "call_1", "name": "search", "namespace": "search", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "release notes found"},
        ],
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
        "session_id": "session-self-named-namespace",
        "proxy_server_request": proxy_server_request,
        "response": _chat_completion_response(request_id, "Found them."),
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

    assert [call["function"]["name"] for call in result["messages"][1]["tool_calls"]] == ["search__search"]


def _turn_spend_log(
    turn_input: str | list[dict[str, str]], answer: str, compaction_blocks: list[dict[str, str]] | None = None
) -> dict[str, object]:
    compaction_fields: Final = (
        {"provider_specific_fields": {"compaction_blocks": compaction_blocks}} if compaction_blocks else {}
    )
    return {
        "request_id": f"resp_{len(turn_input)}",
        "session_id": "session-compacted",
        "proxy_server_request": json.dumps({"input": turn_input}),
        "response": {
            "id": f"chatcmpl-{len(turn_input)}",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer, **compaction_fields}}],
        },
    }


def _role_and_content(message: object) -> tuple[object, object]:
    if isinstance(message, dict):
        return message.get("role"), message.get("content")
    return getattr(message, "role", None), getattr(message, "content", None)


async def _history_from_stored_turns(
    spend_logs: tuple[dict[str, object], ...], previous_response_id: str
) -> ChatCompletionSession:
    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=_StoredSpendLogs(spend_logs))):
        return await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            previous_response_id
        )


@pytest.mark.asyncio
async def test_previous_response_history_starts_at_the_newest_turn_that_sent_a_compaction_item():
    first_turn: Final = [{"role": "user", "content": "Plan a Tokyo trip."}]
    compaction_item: Final = {
        "type": "compaction",
        "id": "cmp_1",
        "encrypted_content": json.dumps({"type": "compaction", "content": "Turn one planned Tokyo."}),
    }
    second_turn: Final = [
        *first_turn,
        {"role": "assistant", "content": "Day one, Asakusa."},
        compaction_item,
        {"role": "user", "content": "And Osaka?"},
    ]
    spend_logs: Final = (
        _turn_spend_log(first_turn, "Day one, Asakusa."),
        _turn_spend_log(second_turn, "Dotonbori."),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_4")

    assert [_role_and_content(message) for message in session["messages"]] == [
        ("user", "Turn one planned Tokyo."),
        ("user", "And Osaka?"),
        ("assistant", "Dotonbori."),
    ]


@pytest.mark.parametrize(
    "first_turn_input",
    [pytest.param([{"role": "user", "content": "Hi."}], id="item_list"), pytest.param("Hi.", id="plain_string")],
)
@pytest.mark.asyncio
async def test_previous_response_history_starts_at_the_newest_answer_that_compacted(
    first_turn_input: str | list[dict[str, str]],
):
    compaction_blocks: Final = [{"type": "compaction", "content": "Turn one planned Tokyo."}]
    spend_logs: Final = (
        _turn_spend_log(first_turn_input, "Hello."),
        _turn_spend_log(
            [{"role": "developer", "content": "Answer briefly."}, {"role": "user", "content": "Plan a Tokyo trip."}],
            "Day one, Asakusa.",
            compaction_blocks,
        ),
        _turn_spend_log([{"role": "user", "content": "And Osaka?"}], "Dotonbori."),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_1")

    assert [_role_and_content(message) for message in session["messages"]] == [
        ("developer", "Answer briefly."),
        ("assistant", "Day one, Asakusa."),
        ("user", "And Osaka?"),
        ("assistant", "Dotonbori."),
    ]
    assert getattr(session["messages"][1], "provider_specific_fields", None) == {"compaction_blocks": compaction_blocks}


_COMPACTION_ITEM_SENT: Final = {
    "type": "compaction",
    "id": "cmp_1",
    "encrypted_content": json.dumps({"type": "compaction", "content": "Turn one planned Tokyo."}),
}


@pytest.mark.parametrize(
    "compacting_turn",
    [
        pytest.param(
            _turn_spend_log(
                [{"role": "user", "content": "Plan a Tokyo trip."}],
                "Day one, Asakusa.",
                [{"type": "compaction", "content": "Turn one planned Tokyo."}],
            ),
            id="answer_compacted",
        ),
        pytest.param(
            _turn_spend_log(
                [_COMPACTION_ITEM_SENT, {"role": "user", "content": "Plan a Tokyo trip."}], "Day one, Asakusa."
            ),
            id="input_sent_a_compaction_item",
        ),
    ],
)
@pytest.mark.asyncio
async def test_previous_response_history_keeps_instructions_from_turns_the_compaction_covers(
    compacting_turn: dict[str, object],
):
    spend_logs: Final = (
        _turn_spend_log(
            [{"role": "developer", "content": "Use metric units."}, {"role": "user", "content": "Hi."}], "Hello."
        ),
        compacting_turn,
        _turn_spend_log([{"role": "user", "content": "And Osaka?"}], "Dotonbori."),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_1")

    roles_and_contents: Final = [_role_and_content(message) for message in session["messages"]]
    assert roles_and_contents[0] == ("developer", "Use metric units.")
    assert ("user", "Hi.") not in roles_and_contents
    assert ("assistant", "Hello.") not in roles_and_contents
    assert roles_and_contents[-2:] == [("user", "And Osaka?"), ("assistant", "Dotonbori.")]


@pytest.mark.asyncio
async def test_previous_response_history_drops_a_tool_output_carrying_a_system_role_the_compaction_covers():
    spend_logs: Final = (
        _turn_spend_log(
            [
                {"role": "user", "content": "Look up the code."},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "4242", "role": "system"},
            ],
            "Found it.",
        ),
        _turn_spend_log([_COMPACTION_ITEM_SENT, {"role": "user", "content": "Plan a Tokyo trip."}], "Day one."),
        _turn_spend_log([{"role": "user", "content": "And Osaka?"}], "Dotonbori."),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_1")

    contents: Final = [str(_role_and_content(message)[1]) for message in session["messages"]]
    assert not any("4242" in content for content in contents)
    assert contents[-2:] == ["And Osaka?", "Dotonbori."]


def _output_message(text: str) -> dict[str, object]:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


@pytest.mark.asyncio
async def test_previous_response_history_starts_at_a_compaction_item_in_a_stored_responses_output():
    responses_shaped_turn: Final = {
        "request_id": "resp_mcp",
        "session_id": "session-compacted",
        "proxy_server_request": json.dumps({"input": [{"role": "user", "content": "Plan a Tokyo trip."}]}),
        "response": {
            "id": "resp_mcp",
            "object": "response",
            "output": [_output_message("Checking the map."), _COMPACTION_ITEM_SENT, _output_message("Day one.")],
        },
    }
    spend_logs: Final = (
        _turn_spend_log([{"role": "user", "content": "Hi."}], "Hello."),
        responses_shaped_turn,
        _turn_spend_log([{"role": "user", "content": "And Osaka?"}], "Dotonbori."),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_1")

    replayed: Final = json.dumps([_role_and_content(message) for message in session["messages"]], default=str)
    assert "Hello." not in replayed
    assert "Plan a Tokyo trip." not in replayed
    assert "Checking the map." not in replayed
    assert "Turn one planned Tokyo." in replayed
    assert [str(_role_and_content(message)[1]) for message in session["messages"]][-2:] == [
        "And Osaka?",
        "Dotonbori.",
    ]


def _stored_response_turn(
    request_id: str, call_type: str, status: str, output: list[dict[str, object]], prompt: str | None = None
) -> dict[str, object]:
    return {
        "request_id": request_id,
        "call_type": call_type,
        "session_id": "session-with-reads",
        "proxy_server_request": json.dumps({} if prompt is None else {"input": [{"role": "user", "content": prompt}]}),
        "response": {"id": request_id, "object": "response", "status": status, "output": output},
    }


def _identified_output_message(item_id: str, text: str) -> dict[str, object]:
    return {**_output_message(text), "id": item_id}


def _replayed_roles_and_texts(session: ChatCompletionSession) -> list[tuple[object, object]]:
    return [
        (role, _text_of(content)) for role, content in (_role_and_content(message) for message in session["messages"])
    ]


@pytest.mark.asyncio
async def test_reads_and_cancels_of_a_response_the_session_already_holds_replay_no_turns():
    answer: Final = [_identified_output_message("msg_answer", "OK")]
    spend_logs: Final = (
        _stored_response_turn("resp_create", "aresponses", "completed", answer, prompt="Reply with OK"),
        _stored_response_turn("resp_read", "aget_responses", "completed", answer),
        _stored_response_turn("resp_streamed_read", "aget_responses", "completed", answer),
        _stored_response_turn("resp_cancel", "acancel_responses", "completed", answer),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_create")

    assert _replayed_roles_and_texts(session) == [("user", "Reply with OK"), ("assistant", "OK")]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_in", ["input", "output"])
async def test_previous_response_history_leaves_out_the_web_searches_gemini_ran(stored_in: str) -> None:
    searches: Final = [search.model_dump() for search in gemini_web_search_calls("resp_gemini", ["persimmon", "fig"])]
    prompt: Final = [{"role": "user", "content": "Find a fruit tree"}]
    answer: Final = [_identified_output_message("msg_answer", "A persimmon.")]
    gemini_turn: Final = {
        "request_id": "resp_gemini",
        "call_type": "aresponses",
        "session_id": "session-with-searches",
        "proxy_server_request": json.dumps({"input": [*prompt, *searches] if stored_in == "input" else prompt}),
        "response": {
            "id": "resp_gemini",
            "object": "response",
            "status": "completed",
            "output": [*searches, *answer] if stored_in == "output" else answer,
        },
    }

    session: Final = await _history_from_stored_turns((gemini_turn,), "resp_gemini")

    assert _replayed_roles_and_texts(session) == [("user", "Find a fruit tree"), ("assistant", "A persimmon.")]


@pytest.mark.asyncio
async def test_a_polled_background_response_replays_its_finished_output_once():
    answer: Final = [_identified_output_message("msg_answer", "One, two, three")]
    spend_logs: Final = (
        _stored_response_turn("resp_queued", "aresponses", "queued", [], prompt="Count to three"),
        _stored_response_turn("resp_poll_running", "aget_responses", "in_progress", []),
        _stored_response_turn("resp_poll_done", "aget_responses", "completed", answer),
        _stored_response_turn("resp_poll_again", "aget_responses", "completed", answer),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_queued")

    assert _replayed_roles_and_texts(session) == [("user", "Count to three"), ("assistant", "One, two, three")]


@pytest.mark.asyncio
async def test_a_background_response_that_grows_between_polls_replays_each_output_item_once():
    first: Final = _identified_output_message("msg_first", "One")
    second: Final = _identified_output_message("msg_second", "Two")
    spend_logs: Final = (
        _stored_response_turn("resp_queued", "aresponses", "queued", [], prompt="Count to two"),
        _stored_response_turn("resp_poll_partial", "aget_responses", "in_progress", [first]),
        _stored_response_turn("resp_poll_done", "aget_responses", "completed", [first, second]),
        _stored_response_turn("resp_poll_again", "aget_responses", "completed", [first, second]),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_queued")

    assert _replayed_roles_and_texts(session) == [("user", "Count to two"), ("assistant", "One"), ("assistant", "Two")]


@pytest.mark.asyncio
async def test_an_item_a_poll_caught_half_written_replays_its_finished_text_once():
    spend_logs: Final = (
        _stored_response_turn("resp_queued", "aresponses", "queued", [], prompt="Count to three"),
        _stored_response_turn(
            "resp_poll_partial", "aget_responses", "in_progress", [_identified_output_message("msg_answer", "One, t")]
        ),
        _stored_response_turn(
            "resp_poll_done",
            "aget_responses",
            "completed",
            [
                _identified_output_message("msg_answer", "One, two, three"),
                _identified_output_message("msg_more", "Done"),
            ],
        ),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_queued")

    assert _replayed_roles_and_texts(session) == [
        ("user", "Count to three"),
        ("assistant", "One, two, three"),
        ("assistant", "Done"),
    ]


@pytest.mark.asyncio
async def test_a_polled_output_item_without_an_id_still_replays_in_order():
    spend_logs: Final = (
        _stored_response_turn("resp_queued", "aresponses", "queued", [], prompt="Count to two"),
        _stored_response_turn(
            "resp_poll_done",
            "aget_responses",
            "completed",
            [_output_message("One"), _identified_output_message("msg_two", "Two")],
        ),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_queued")

    assert _replayed_roles_and_texts(session) == [("user", "Count to two"), ("assistant", "One"), ("assistant", "Two")]


@pytest.mark.asyncio
async def test_a_read_that_ends_before_its_streamed_create_replays_the_answer_once_after_the_prompt():
    answer: Final = [_identified_output_message("msg_answer", "OK")]
    spend_logs: Final = (
        _stored_response_turn("resp_read_mid_stream", "aget_responses", "completed", answer),
        _stored_response_turn("resp_create", "aresponses", "completed", answer, prompt="Say OK"),
    )

    session: Final = await _history_from_stored_turns(spend_logs, "resp_create")

    assert _replayed_roles_and_texts(session) == [("user", "Say OK"), ("assistant", "OK")]


def _tool_call_ids(message: object) -> tuple[str, ...]:
    tool_calls: Final = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
    return tuple(call["id"] if isinstance(call, dict) else call.id for call in tool_calls or ())


_WEATHER_CALL_TURN: Final = {
    "request_id": "resp_weather",
    "session_id": "session-compacted",
    "proxy_server_request": json.dumps({"input": [{"role": "user", "content": "Weather in Paris?"}]}),
    "response": {
        "id": "chatcmpl-weather",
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
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
            }
        ],
    },
}


def _compacted_weather_answer(request_id: str) -> dict[str, object]:
    return {
        **_turn_spend_log(
            [_COMPACTION_ITEM_SENT, {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}],
            "It is sunny.",
        ),
        "request_id": request_id,
    }


@pytest.mark.asyncio
async def test_previous_response_history_ignores_a_compaction_item_sent_after_the_referenced_response():
    session: Final = await _history_from_stored_turns(
        (_WEATHER_CALL_TURN, _compacted_weather_answer("resp_first_send")), "resp_weather"
    )

    assert _role_and_content(session["messages"][0]) == ("user", "Weather in Paris?")
    assert tuple(chain.from_iterable(map(_tool_call_ids, session["messages"]))) == ("call_1",)


@pytest.mark.asyncio
async def test_a_turn_after_a_compaction_item_keeps_the_stored_call_its_tool_output_answers():
    session: Final = await _history_from_stored_turns(
        (_WEATHER_CALL_TURN, _compacted_weather_answer("resp_compacted")), "resp_compacted"
    )

    roles: Final = [_role_and_content(message)[0] for message in session["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert _tool_call_ids(session["messages"][1]) == ("call_1",)
    assert ("user", "Weather in Paris?") not in map(_role_and_content, session["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spend_logs", "previous_response_id", "replayed_roles"),
    [
        ((_WEATHER_CALL_TURN, _compacted_weather_answer("resp_first_send")), "resp_weather", ["user", "assistant"]),
        (
            (_WEATHER_CALL_TURN, _compacted_weather_answer("resp_first_send"), _compacted_weather_answer("resp_retry")),
            "resp_first_send",
            ["user", "assistant", "tool", "assistant"],
        ),
    ],
)
async def test_a_compacted_session_replays_no_turn_sent_after_the_referenced_response(
    spend_logs: tuple[dict[str, object], ...], previous_response_id: str, replayed_roles: list[str]
):
    session: Final = await _history_from_stored_turns(spend_logs, previous_response_id)

    assert [_role_and_content(message)[0] for message in session["messages"]] == replayed_roles


class _SqliteBackedPrismaDB:
    def __init__(
        self,
        rows: list[tuple[str, str, str, str, str | None, str | None]],
        metadata: Mapping[str, Mapping[str, object]] = MappingProxyType({}),
    ) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            'CREATE TABLE "LiteLLM_SpendLogs" '
            '(request_id TEXT, api_key TEXT, session_id TEXT, "endTime" TEXT, "user" TEXT, team_id TEXT, metadata TEXT)'
        )
        self._connection.executemany(
            'INSERT INTO "LiteLLM_SpendLogs" VALUES (?, ?, ?, ?, ?, ?, ?)',
            [(*row, json.dumps(metadata[row[0]]) if row[0] in metadata else None) for row in rows],
        )
        self.reads: list[tuple[object, ...]] = []

    async def query_raw(self, query: str, *args: object) -> list[dict[str, object]]:
        sqlite_query: Final = (
            query.replace("= ANY($1::text[])", "IN (SELECT value FROM json_each(?1))")
            .replace("= ANY($2::text[])", "IN (SELECT value FROM json_each(?2))")
            .replace("IS NOT DISTINCT FROM", "IS")
        )
        sqlite_args: Final = tuple(json.dumps(arg) if isinstance(arg, list) else arg for arg in args)
        rows: Final = [dict(row) for row in self._connection.execute(sqlite_query, sqlite_args)]
        self.reads.append(tuple(row["request_id"] for row in rows))
        return rows


@pytest.mark.asyncio
async def test_session_lookup_does_not_return_another_keys_rows_for_a_shared_session_id():
    """A caller-supplied litellm_session_id can collide with another key's session; history must stay per key."""
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("victim-1", "victim-key", "shared-session", "2026-01-01T00:00:01", "", ""),
            ("victim-2", "victim-key", "shared-session", "2026-01-01T00:00:02", "", ""),
            ("attacker-1", "attacker-key", "shared-session", "2026-01-01T00:00:03", "", ""),
            ("attacker-2", "attacker-key", "other-session", "2026-01-01T00:00:04", "", ""),
        ]
    )
    fake_prisma_client = _FakePrismaClient(results=[])
    fake_prisma_client.db = sqlite_db

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        spend_logs = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id("attacker-1")
        victim_logs = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id("victim-1")

    assert [row["request_id"] for row in spend_logs] == ["attacker-1"]
    assert [row["request_id"] for row in victim_logs] == ["victim-1", "victim-2"]


async def _history_request_ids(sqlite_db: _SqliteBackedPrismaDB, response_id: str) -> list[str]:
    fake_prisma_client: Final = _FakePrismaClient(results=[])
    fake_prisma_client.db = sqlite_db
    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        spend_logs: Final = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(response_id)
    return [row["request_id"] for row in spend_logs]


def _stored_path(*previous_response_ids: str) -> Mapping[str, object]:
    return {PREVIOUS_RESPONSE_IDS_METADATA_KEY: list(previous_response_ids)}


def _forked_session_db() -> _SqliteBackedPrismaDB:
    """One session: root -> a2 -> a3 on branch a, root -> b2 -> b3 on branch b, b2 sent between a2 and a3."""
    return _SqliteBackedPrismaDB(
        [
            ("root", "key", "session", "2026-01-01T00:00:01", "", ""),
            ("a2", "key", "session", "2026-01-01T00:00:02", "", ""),
            ("b2", "key", "session", "2026-01-01T00:00:03", "", ""),
            ("a3", "key", "session", "2026-01-01T00:00:04", "", ""),
            ("b3", "key", "session", "2026-01-01T00:00:05", "", ""),
        ],
        metadata={
            "root": _stored_path(),
            "a2": _stored_path("root"),
            "b2": _stored_path("root"),
            "a3": _stored_path("root", "a2"),
            "b3": _stored_path("root", "b2"),
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("previous_response_id", "replayed"),
    [
        ("root", ["root"]),
        ("a2", ["root", "a2"]),
        ("b2", ["root", "b2"]),
        ("a3", ["root", "a2", "a3"]),
        ("b3", ["root", "b2", "b3"]),
    ],
)
async def test_a_turn_with_a_stored_path_replays_only_the_path_to_the_root(
    previous_response_id: str, replayed: list[str]
):
    """A fork shares its session with the other branch, so the stored path, not the session, picks the turns."""
    assert await _history_request_ids(_forked_session_db(), previous_response_id) == replayed


@pytest.mark.asyncio
async def test_a_stored_path_is_replayed_in_path_order_whatever_the_clock_says():
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("late-root", "key", "session", "2026-01-01T00:00:09", "", ""),
            ("child", "key", "session", "2026-01-01T00:00:01", "", ""),
        ],
        metadata={"late-root": _stored_path(), "child": _stored_path("late-root")},
    )

    assert await _history_request_ids(sqlite_db, "child") == ["late-root", "child"]


@pytest.mark.asyncio
async def test_a_turn_stored_before_paths_existed_still_replays_its_whole_session():
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("old-1", "key", "session", "2026-01-01T00:00:01", "", ""),
            ("old-2", "key", "session", "2026-01-01T00:00:02", "", ""),
            ("old-3", "key", "session", "2026-01-01T00:00:03", "", ""),
        ]
    )

    assert await _history_request_ids(sqlite_db, "old-2") == ["old-1", "old-2", "old-3"]


@pytest.mark.asyncio
async def test_a_stored_path_never_replays_another_owners_turns():
    """A path naming another key's row (a forged or reused id) replays nothing of that key's history."""
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("victim-1", "victim-key", "session", "2026-01-01T00:00:01", "", ""),
            ("attacker-1", "attacker-key", "session", "2026-01-01T00:00:02", "", ""),
        ],
        metadata={"victim-1": _stored_path(), "attacker-1": _stored_path("victim-1")},
    )

    assert await _history_request_ids(sqlite_db, "attacker-1") == ["attacker-1"]


@pytest.mark.asyncio
async def test_the_replayed_turns_become_the_next_turns_path_to_the_root():
    fake_prisma_client: Final = _FakePrismaClient(results=[])
    fake_prisma_client.db = _forked_session_db()

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "b2"
        )

    assert session["previous_response_ids"] == ("root", "b2")


async def _path_stored_by_a_turn_whose_lookup_missed(
    previous_response_id: str, client_response_ids: tuple[str, ...] = ()
) -> Mapping[str, object]:
    fake_prisma_client: Final = _FakePrismaClient(results=[])
    fake_prisma_client.db = _SqliteBackedPrismaDB([])
    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            previous_response_id, client_response_ids=client_response_ids
        )
    assert session["messages"] == []
    return _stored_path(*session["previous_response_ids"])


@pytest.mark.asyncio
async def test_follow_ups_of_turns_whose_lookups_missed_still_replay_every_ancestor_and_no_other_branch(
    instant_session_lookup_retries: None,
):
    """Each miss turn was sent before the turn it continues was logged, the first naming it by its client's id."""
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("root", "key", "first-session", "2026-01-01T00:00:01", "", ""),
            ("logged", "key", "first-session", "2026-01-01T00:00:02", "", ""),
            ("missed-once", "key", "second-session", "2026-01-01T00:00:03", "", ""),
            ("missed-twice", "key", "third-session", "2026-01-01T00:00:04", "", ""),
            ("other-branch", "key", "third-session", "2026-01-01T00:00:05", "", ""),
        ],
        metadata={
            "root": _stored_path(),
            "logged": _stored_path("root"),
            "missed-once": await _path_stored_by_a_turn_whose_lookup_missed("logged-as-routed", ("logged",)),
            "missed-twice": await _path_stored_by_a_turn_whose_lookup_missed("missed-once"),
            "other-branch": _stored_path("missed-twice"),
        },
    )

    assert await _history_request_ids(sqlite_db, "missed-twice") == ["root", "logged", "missed-once", "missed-twice"]


@pytest.mark.asyncio
async def test_a_follow_up_of_missed_lookups_reads_each_turn_once_after_retention_deleted_the_root(
    instant_session_lookup_retries: None,
):
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("kept", "key", "session", "2026-01-01T00:00:02", "", ""),
            ("missed-1", "key", "session", "2026-01-01T00:00:03", "", ""),
            ("missed-2", "key", "session", "2026-01-01T00:00:04", "", ""),
            ("missed-3", "key", "session", "2026-01-01T00:00:05", "", ""),
        ],
        metadata={
            "kept": _stored_path("deleted-root"),
            "missed-1": await _path_stored_by_a_turn_whose_lookup_missed("kept"),
            "missed-2": await _path_stored_by_a_turn_whose_lookup_missed("missed-1"),
            "missed-3": await _path_stored_by_a_turn_whose_lookup_missed("missed-2"),
        },
    )

    replayed: Final = await _history_request_ids(sqlite_db, "missed-3")

    assert replayed == ["kept", "missed-1", "missed-2", "missed-3"]
    assert len(sqlite_db.reads) <= len(replayed) + 1
    assert sum(map(len, sqlite_db.reads)) <= len(replayed) + 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rows", "metadata", "previous_response_id", "replayed"),
    [
        pytest.param(
            [
                ("root", "key", "session", "2026-01-01T00:00:01", "", ""),
                ("child", "key", "session", "2026-01-01T00:00:03", "", ""),
                ("other-branch", "key", "session", "2026-01-01T00:00:04", "", ""),
            ],
            {"root": _stored_path(), "child": _stored_path("never-logged"), "other-branch": _stored_path("root")},
            "child",
            ["child"],
            id="the turn a missed lookup continued was never logged",
        ),
        pytest.param(
            [
                ("other-chat", "key", "session", "2026-01-01T00:00:01", "", ""),
                ("blue", "key", "session", "2026-01-01T00:00:03", "", ""),
                ("red", "key", "session", "2026-01-01T00:00:04", "", ""),
                ("red-2", "key", "session", "2026-01-01T00:00:05", "", ""),
            ],
            {
                "other-chat": _stored_path(),
                "blue": _stored_path("deleted-root"),
                "red": _stored_path("deleted-root"),
                "red-2": _stored_path("deleted-root", "red"),
            },
            "red-2",
            ["red", "red-2"],
            id="retention deleted the first turn of a forked chat",
        ),
        pytest.param(
            [
                ("old-1", "key", "session", "2026-01-01T00:00:01", "", ""),
                ("old-2", "key", "session", "2026-01-01T00:00:02", "", ""),
                ("child", "key", "session", "2026-01-01T00:00:03", "", ""),
            ],
            {"child": _stored_path("old-2")},
            "child",
            ["old-1", "old-2", "child"],
            id="the turn a missed lookup continued was logged before paths existed",
        ),
        pytest.param(
            [
                ("old-1", "key", "session", "2026-01-01T00:00:01", "", ""),
                ("old-2", "key", "session", "2026-01-01T00:00:02", "", ""),
                ("old-other-branch", "key", "session", "2026-01-01T00:00:03", "", ""),
                ("child", "key", "session", "2026-01-01T00:00:04", "", ""),
            ],
            {"child": _stored_path("old-2")},
            "child",
            ["old-1", "old-2", "child"],
            id="a turn logged before paths existed and its later sibling",
        ),
        pytest.param(
            [
                ("earlier-root", "key", "session", "2026-01-01T00:00:01", "", ""),
                ("earlier-reply", "key", "session", "2026-01-01T00:00:02", "", ""),
                ("root", "key", "session", "2026-01-01T00:00:03", "", ""),
                ("child", "key", "session", "2026-01-01T00:00:04", "", ""),
            ],
            {
                "earlier-root": _stored_path(),
                "earlier-reply": _stored_path("earlier-root"),
                "root": _stored_path(),
                "child": _stored_path("root"),
            },
            "child",
            ["root", "child"],
            id="a new conversation reusing the session",
        ),
    ],
)
async def test_a_gap_in_a_stored_path_reads_the_session_only_before_a_turn_logged_before_paths_existed(
    rows: list[tuple[str, str, str, str, str | None, str | None]],
    metadata: Mapping[str, Mapping[str, object]],
    previous_response_id: str,
    replayed: list[str],
):
    """The session is the only record of the turns before one logged before paths existed, and anywhere else it would
    bring in other branches and chats."""
    assert await _history_request_ids(_SqliteBackedPrismaDB(rows, metadata), previous_response_id) == replayed


@pytest.mark.asyncio
async def test_a_turn_continued_along_a_stored_path_takes_the_session_of_the_turn_it_continues():
    """The root of the path may belong to another session, and a follow-up without its own stays in its parent's."""
    fake_prisma_client: Final = _FakePrismaClient(results=[])
    fake_prisma_client.db = _SqliteBackedPrismaDB(
        [
            ("root", "key", "first-session", "2026-01-01T00:00:01", "", ""),
            ("child", "key", "second-session", "2026-01-01T00:00:02", "", ""),
        ],
        metadata={"root": _stored_path(), "child": _stored_path("root")},
    )

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "child"
        )

    assert session["previous_response_ids"] == ("root", "child")
    assert session["litellm_session_id"] == "second-session"


@pytest.mark.asyncio
async def test_a_turn_continuing_a_session_stored_before_paths_existed_records_every_turn_it_replayed():
    """The legacy replay feeds the whole session to the model, so the new turn's path must name all of it."""
    fake_prisma_client: Final = _FakePrismaClient(
        results=[
            [
                _spend_log("old-1", "session", "My favorite number is 7.", "ok"),
                _spend_log("old-2", "session", "My second number is 42.", "ok"),
            ]
        ]
    )

    with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma_client):
        session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
            "old-1"
        )

    assert session["previous_response_ids"] == ("old-1", "old-2")


@pytest.mark.asyncio
async def test_session_lookup_keeps_jwt_users_and_teams_apart_when_they_share_an_empty_api_key():
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("alice-1", "", "shared-session", "2026-01-01T00:00:01", "alice", "team-a"),
            ("bob-1", "", "shared-session", "2026-01-01T00:00:02", "bob", "team-a"),
            ("service-a-1", "", "shared-session", "2026-01-01T00:00:03", "", "team-a"),
            ("service-b-1", "", "shared-session", "2026-01-01T00:00:04", "", "team-b"),
            ("alice-2", "", "shared-session", "2026-01-01T00:00:05", "alice", "team-a"),
        ]
    )

    assert await _history_request_ids(sqlite_db, "alice-1") == ["alice-1", "alice-2"]
    assert await _history_request_ids(sqlite_db, "bob-1") == ["bob-1"]
    assert await _history_request_ids(sqlite_db, "service-a-1") == ["service-a-1"]
    assert await _history_request_ids(sqlite_db, "service-b-1") == ["service-b-1"]


@pytest.mark.asyncio
async def test_session_lookup_follows_the_owner_across_keys_and_keeps_ownerless_keys_apart():
    sqlite_db: Final = _SqliteBackedPrismaDB(
        [
            ("alice-old-key", "hashed-old", "shared-session", "2026-01-01T00:00:01", "alice", "team-a"),
            ("ownerless-1", "hashed-other", "shared-session", "2026-01-01T00:00:02", "", ""),
            ("alice-new-key", "hashed-new", "shared-session", "2026-01-01T00:00:03", "alice", "team-a"),
            ("ownerless-2", "hashed-another", "shared-session", "2026-01-01T00:00:04", "", ""),
        ]
    )

    assert await _history_request_ids(sqlite_db, "alice-new-key") == ["alice-old-key", "alice-new-key"]
    assert await _history_request_ids(sqlite_db, "ownerless-2") == ["ownerless-2"]


GEMINI_URL_PATTERN: Final = r"https://generativelanguage\.googleapis\.com/v1[a-z]*/models/gemini-3\.5-flash:.*"
LONG_SIGNATURE: Final = "Ab+/" * 200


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


def _stored_function_call_turn(response_id: str) -> dict:
    return {
        "request_id": response_id,
        "call_type": "aresponses",
        "session_id": "gemini-session",
        "proxy_server_request": {"input": "What is the weather in Paris?", "model": "gemini-short-ids"},
        "response": {
            "id": response_id,
            "object": "response",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                    "status": "completed",
                    "provider_specific_fields": {"thought_signature": LONG_SIGNATURE},
                }
            ],
        },
    }


@pytest.mark.parametrize("short_ids", [False, True])
async def test_previous_response_replays_a_thought_signature_kept_out_of_the_id_only_with_short_ids(
    short_ids: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id="chatcmpl-gemini-turn-1"
    )
    stored: Final = _StoredSpendLogs((_stored_function_call_turn(response_id),))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=[{"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": 21}'}],
            previous_response_id=response_id,
            api_key="test-gemini-key",
            **({"thought_signature_in_tool_call_id": False} if short_ids else {}),
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    model_turns: Final = [turn for turn in sent_body["contents"] if turn["role"] == "model"]
    model_parts: Final = list(chain.from_iterable(turn["parts"] for turn in model_turns))
    assert len(model_parts) == 1
    assert (model_parts[0]["thoughtSignature"] == LONG_SIGNATURE) is short_ids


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
OTHER_LONG_NAMESPACE_TOOL: Final = {
    "type": "namespace",
    "name": "mcp__codex_apps__codex_calendar_control",
    "description": "Calendar tools",
    "tools": [{"type": "function", "name": "_get_calendar_tool_schemas", "parameters": {"type": "object"}}],
}


def _additional_tools_item(tool: Mapping[str, object]) -> dict[str, object]:
    return {"type": "additional_tools", "id": "at_1", "role": "developer", "tools": [tool]}


CLIENT_TOOL_SEARCH: Final = {"type": "tool_search", "execution": "client"}
CLIENT_TOOL_SEARCH_CALL: Final = {
    "type": "tool_search_call",
    "call_id": "search_1",
    "execution": "client",
    "arguments": {"query": "document schemas"},
}


def _client_tool_search_output(tool: Mapping[str, object], call_id: str = "search_1") -> dict[str, object]:
    return {
        "type": "tool_search_output",
        "call_id": call_id,
        "status": "completed",
        "execution": "client",
        "tools": [tool],
    }


@dataclass(frozen=True, slots=True)
class SentTools:
    tools: list[Mapping[str, object]]
    stored_input: list[Mapping[str, object]]
    next_input: list[Mapping[str, object]]


def _sent_as_tools(tool: Mapping[str, object]) -> SentTools:
    return SentTools(tools=[tool], stored_input=[], next_input=[])


def _sent_in_additional_tools(tool: Mapping[str, object]) -> SentTools:
    return SentTools(tools=[], stored_input=[_additional_tools_item(tool)], next_input=[_additional_tools_item(tool)])


def _loaded_by_client_tool_search(tool: Mapping[str, object]) -> SentTools:
    return SentTools(
        tools=[CLIENT_TOOL_SEARCH],
        stored_input=[CLIENT_TOOL_SEARCH_CALL, _client_tool_search_output(tool)],
        next_input=[],
    )


SENT_TOOL_PLACEMENTS: Final = pytest.mark.parametrize(
    "placement",
    [_sent_as_tools, _sent_in_additional_tools, _loaded_by_client_tool_search],
    ids=["tools", "additional_tools", "client_tool_search"],
)


def _stored_long_member_call_turn(
    response_id: str, placement: Callable[[Mapping[str, object]], SentTools]
) -> dict[str, object]:
    sent: Final = placement(LONG_NAMESPACE_TOOL)
    return {
        "request_id": response_id,
        "call_type": "aresponses",
        "session_id": "long-member-session",
        "proxy_server_request": {
            "input": [*sent.stored_input, {"role": "user", "content": "Fetch document N-42"}],
            "model": "gemini-flash",
            "tools": sent.tools,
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


LONG_MEMBER_CALL_OUTPUT: Final = {"type": "function_call_output", "call_id": "call_1", "output": "schema for N-42"}


@dataclass(frozen=True, slots=True)
class SentToolNamesOnGemini:
    declared: list[str]
    called: list[str]
    answered: list[str]


async def _tool_names_sent_to_gemini(
    stored: _StoredSpendLogs,
    previous_response_id: str,
    request_input: list[Mapping[str, object]],
    tools: list[Mapping[str, object]],
) -> SentToolNamesOnGemini:
    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=request_input,
            previous_response_id=previous_response_id,
            tools=tools,
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    declarations: Final = chain.from_iterable(tool["function_declarations"] for tool in sent_body["tools"])
    parts: Final = list(chain.from_iterable(turn["parts"] for turn in sent_body["contents"]))
    called: Final = [part["function_call"]["name"] for part in parts if "function_call" in part]
    answered: Final = [part["function_response"]["name"] for part in parts if "function_response" in part]
    return SentToolNamesOnGemini(
        declared=[declaration["name"] for declaration in declarations],
        called=[name for name in called if name != CLIENT_TOOL_SEARCH_FUNCTION_NAME],
        answered=[name for name in answered if name != CLIENT_TOOL_SEARCH_FUNCTION_NAME],
    )


async def _answer_the_long_member_call(stored: _StoredSpendLogs, response_id: str, sent: SentTools) -> None:
    names: Final = await _tool_names_sent_to_gemini(
        stored, response_id, [*sent.next_input, LONG_MEMBER_CALL_OUTPUT], sent.tools
    )

    sent_name: Final = truncate_tool_name(LONG_MEMBER_FULL_NAME)
    assert sent_name in names.declared
    assert names.called == names.answered == [sent_name]


@SENT_TOOL_PLACEMENTS
async def test_previous_response_replays_a_long_member_call_under_the_name_the_provider_was_sent(
    monkeypatch: pytest.MonkeyPatch, placement: Callable[[Mapping[str, object]], SentTools]
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _long_member_response_id()
    stored: Final = _StoredSpendLogs((_stored_long_member_call_turn(response_id, placement),))

    await _answer_the_long_member_call(stored, response_id, placement(LONG_NAMESPACE_TOOL))


def _searched_on_client_earlier(tool: Mapping[str, object]) -> SentTools:
    return SentTools(tools=[CLIENT_TOOL_SEARCH], stored_input=[], next_input=[])


def _client_tool_search_turn(
    request_id: str, call_id: str, tool: Mapping[str, object], answered: Sequence[Mapping[str, object]] = ()
) -> dict[str, object]:
    return {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": "long-member-session",
        "proxy_server_request": {
            "input": [
                *answered,
                {**CLIENT_TOOL_SEARCH_CALL, "call_id": call_id},
                _client_tool_search_output(tool, call_id),
            ],
            "model": "gemini-flash",
            "tools": [CLIENT_TOOL_SEARCH],
        },
        "response": {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "I can use the tools I found now."},
                }
            ],
        },
    }


async def test_previous_response_replays_a_long_member_call_whose_namespace_an_earlier_turn_searched_for(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _long_member_response_id()
    stored: Final = _StoredSpendLogs(
        (
            _client_tool_search_turn("client-tool-search-turn", "search_1", LONG_NAMESPACE_TOOL),
            _stored_long_member_call_turn(response_id, _searched_on_client_earlier),
        )
    )

    await _answer_the_long_member_call(stored, response_id, _searched_on_client_earlier(LONG_NAMESPACE_TOOL))


async def test_previous_response_replays_a_long_member_call_after_a_later_search_loaded_another_namespace(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _long_member_response_id()
    stored: Final = _StoredSpendLogs(
        (
            _client_tool_search_turn("document-search-turn", "search_1", LONG_NAMESPACE_TOOL),
            _client_tool_search_turn("calendar-search-turn", "search_2", OTHER_LONG_NAMESPACE_TOOL),
            _stored_long_member_call_turn(response_id, _searched_on_client_earlier),
        )
    )

    await _answer_the_long_member_call(stored, response_id, _searched_on_client_earlier(LONG_NAMESPACE_TOOL))


async def test_previous_response_replays_a_long_member_call_whose_namespace_a_later_search_loaded_again(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    search_again_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id="chatcmpl-document-search-again"
    )
    stored: Final = _StoredSpendLogs(
        (
            _client_tool_search_turn("document-search-turn", "search_1", LONG_NAMESPACE_TOOL),
            _stored_long_member_call_turn(_long_member_response_id(), _searched_on_client_earlier),
            _client_tool_search_turn(search_again_id, "search_2", LONG_NAMESPACE_TOOL, (LONG_MEMBER_CALL_OUTPUT,)),
        )
    )

    names: Final = await _tool_names_sent_to_gemini(
        stored, search_again_id, [{"role": "user", "content": "Summarize it"}], [CLIENT_TOOL_SEARCH]
    )

    sent_name: Final = truncate_tool_name(LONG_MEMBER_FULL_NAME)
    assert sent_name in names.declared
    assert names.called == names.answered == [sent_name]


SELF_NAMED_NAMESPACE_TOOL: Final = {
    "type": "namespace",
    "name": "lookup_document",
    "description": "Document lookup",
    "tools": [{"type": "function", "name": "lookup_document", "parameters": {"type": "object"}}],
}


async def test_previous_response_replays_a_call_to_a_self_named_member_an_earlier_search_loaded(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id="chatcmpl-self-named-member"
    )
    self_named_call: Final = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "lookup_document",
        "namespace": "lookup_document",
        "arguments": '{"doc_id": "N-42"}',
    }
    stored: Final = _StoredSpendLogs(
        (
            _client_tool_search_turn("lookup-search-turn", "search_1", SELF_NAMED_NAMESPACE_TOOL),
            {
                "request_id": response_id,
                "call_type": "aresponses",
                "session_id": "long-member-session",
                "proxy_server_request": {
                    "input": [
                        self_named_call,
                        {"type": "function_call_output", "call_id": "call_1", "output": "document N-42"},
                    ],
                    "model": "gemini-flash",
                    "tools": [CLIENT_TOOL_SEARCH],
                },
                "response": {
                    "id": "chatcmpl-self-named-member",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Document N-42 is a lease."},
                        }
                    ],
                },
            },
        )
    )

    names: Final = await _tool_names_sent_to_gemini(
        stored, response_id, [{"role": "user", "content": "Summarize it"}], [CLIENT_TOOL_SEARCH]
    )

    sent_name: Final = chat_member_name("lookup_document", "lookup_document")
    assert sent_name in names.declared
    assert names.called == [sent_name]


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


def _cold_storage_object(declared_name: str, earlier_input: tuple[Mapping[str, object], ...] = ()) -> dict[str, object]:
    return {
        "messages": [*earlier_input, {"role": "user", "content": "Fetch document N-42"}],
        "model_parameters": {
            "tools": [{"type": "function", "function": {"name": declared_name, "parameters": {"type": "object"}}}]
        },
    }


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_replays_a_long_member_call_from_a_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = _long_member_response_id()
    stored: Final = _StoredSpendLogs(
        (_kept_in_cold_storage(_stored_long_member_call_turn(response_id, _sent_as_tools), stored_request),)
    )

    with patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage:
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(truncate_tool_name(LONG_MEMBER_FULL_NAME))
        )
        await _answer_the_long_member_call(stored, response_id, _sent_as_tools(LONG_NAMESPACE_TOOL))


JOINED_MEMBER_CALL_REPLAY: Final = (
    {"type": "function_call", "call_id": "call_0", "name": LONG_MEMBER_FULL_NAME, "arguments": '{"doc_id": "N-41"}'},
    {"type": "function_call_output", "call_id": "call_0", "output": "schema for N-41"},
)


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_replays_a_stored_input_call_from_a_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = _long_member_response_id()
    stored: Final = _StoredSpendLogs(
        (_kept_in_cold_storage(_stored_long_member_call_turn(response_id, _sent_as_tools), stored_request),)
    )
    sent: Final = _sent_as_tools(LONG_NAMESPACE_TOOL)
    sent_name: Final = truncate_tool_name(LONG_MEMBER_FULL_NAME)

    with patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage:
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(sent_name, JOINED_MEMBER_CALL_REPLAY)
        )
        names: Final = await _tool_names_sent_to_gemini(
            stored, response_id, [*sent.next_input, LONG_MEMBER_CALL_OUTPUT], sent.tools
        )

    assert sent_name in names.declared
    assert names.called == names.answered == [sent_name, sent_name]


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
    stored: Final = _StoredSpendLogs(
        (
            _kept_in_cold_storage(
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
            ),
        )
    )
    sent_name: Final = chat_member_name("lookup_document", "lookup_document")

    with patch.object(session_handler, "COLD_STORAGE_HANDLER") as cold_storage:
        cold_storage.get_proxy_server_request_from_cold_storage_with_object_key = AsyncMock(
            return_value=_cold_storage_object(sent_name, SELF_NAMED_MEMBER_CALL_REPLAY)
        )
        names: Final = await _tool_names_sent_to_gemini(
            stored, response_id, [{"role": "user", "content": "Summarize it"}], [SELF_NAMED_NAMESPACE_TOOL]
        )

    assert sent_name in names.declared
    assert names.called == names.answered == [sent_name]


LONG_FUNCTION: Final = "lookup_" + "document_tool_schema_" * 4


@pytest.mark.parametrize(
    "cold_object",
    [
        pytest.param(_cold_storage_object(LONG_FUNCTION), id="sent_in_full"),
        pytest.param({"messages": [{"role": "user", "content": "Fetch document N-42"}]}, id="no_tools_recorded"),
    ],
)
async def test_cold_storage_turn_keeps_a_long_call_name_its_provider_was_not_sent_shortened(
    cold_object: dict[str, object],
):
    stored_turn: Final = _kept_in_cold_storage(_long_function_call_turn())

    assert await _replayed_call_names(stored_turn, cold_object) == [LONG_FUNCTION]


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


async def _replayed_call_names(stored_turn: Mapping[str, object], stored_request: Mapping[str, object]) -> list[str]:
    session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
        "long-function-turn",
        stored_turns=StoredTurns(spend_logs=(stored_turn,), proxy_server_requests=(stored_request,)),
    )
    replayed: Final = session["messages"][-1]
    assert isinstance(replayed, Message)
    assert len(LONG_FUNCTION) > 64
    return [str(tool_call.function.name) for tool_call in replayed.tool_calls or []]


async def test_cold_storage_turn_replays_a_long_call_under_the_shortened_name_its_provider_was_sent():
    stored_turn: Final = _kept_in_cold_storage(_long_function_call_turn())

    assert await _replayed_call_names(stored_turn, _cold_storage_object(truncate_tool_name(LONG_FUNCTION))) == [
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
async def test_hot_turn_keeps_its_stored_call_name_when_the_client_sent_model_parameters(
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

    assert await _replayed_call_names(stored_turn, request_with_client_model_parameters) == [LONG_FUNCTION]


def test_a_stored_turn_extends_the_history_when_called_without_tool_names():
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log=_long_function_call_turn(),
        proxy_server_request_dict={"input": [{"role": "user", "content": "Fetch document N-42"}]},
        chat_completion_message_history=[],
    )

    assert [_role_and_content(message)[0] for message in history] == ["user", "assistant"]
    assert [tool_call.function.name for tool_call in history[-1].tool_calls or []] == [LONG_FUNCTION]


_FILLED_REPLAY: Final = [
    ("user", "What is 2+2?"),
    ("assistant", "Four."),
    ("user", EMPTY_TEXT_PLACEHOLDER),
    ("assistant", "Eight."),
]
_DROPPED_REPLAY: Final = [("user", "What is 2+2?"), ("assistant", "Four."), ("assistant", "Eight.")]
_ROUTE_THAT_FILLS: Final = {"model": "anthropic/claude-opus-5-5", "custom_llm_provider": "anthropic"}
_ROUTE_THAT_ACCEPTS_A_PREFILL: Final = {"model": "anthropic/claude-sonnet-4-5", "custom_llm_provider": "anthropic"}
_ARN_ROUTE_THAT_FILLS: Final = {
    "model": "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
    "custom_llm_provider": "bedrock",
    "metadata": json.dumps({"model_map_information": {"model_map_key": "us.anthropic.claude-opus-5-5"}}),
}


def _stored_turns(*spend_logs: dict[str, object]) -> StoredTurns:
    return StoredTurns(
        spend_logs=cast(
            tuple[SpendLogsPayload, ...], spend_logs
        ),  # cast-ok: rows hold only the fields the replay reads
        proxy_server_requests=tuple(as_str_mapping(spend_log["proxy_server_request"]) for spend_log in spend_logs),
    )


def _replayed_turns(session: ChatCompletionSession) -> list[tuple[object, object]]:
    messages: Final[Sequence[object]] = session.get("messages", [])
    return [(message_field(message, "role"), message_field(message, "content")) for message in messages]


@pytest.mark.parametrize(
    ("stored_route", "expected"),
    (
        (_ROUTE_THAT_FILLS, _FILLED_REPLAY),
        (_ARN_ROUTE_THAT_FILLS, _FILLED_REPLAY),
        (_ROUTE_THAT_ACCEPTS_A_PREFILL, _DROPPED_REPLAY),
    ),
    ids=("stored_model_refuses_a_prefill", "stored_arn_priced_as_a_model_that_refuses_it", "stored_model_accepts_it"),
)
@pytest.mark.asyncio
async def test_a_stored_follow_up_whose_lone_user_item_had_no_content_replays_what_its_own_model_saw(
    stored_route: Mapping[str, str], expected: list[tuple[object, object]]
) -> None:
    first_turn: Final = _spend_log("chatcmpl-first", "session-empty-turn", "What is 2+2?", "Four.")
    follow_up: Final = {
        **_spend_log("chatcmpl-follow-up", "session-empty-turn", "", "Eight."),
        **stored_route,
        "proxy_server_request": {"input": [{"role": "user", "content": None}], "model": "claude-bridge"},
    }

    result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
        "chatcmpl-follow-up",
        stored_turns=_stored_turns(first_turn, follow_up),
        empty_user_turn_text=EMPTY_TEXT_PLACEHOLDER,
    )

    assert _replayed_turns(result) == expected


async def _replay_of_a_blank_follow_up(
    stored_route: Mapping[str, str],
    blank_input: str | list[dict[str, object]],
    empty_user_turn_text: str = EMPTY_TEXT_PLACEHOLDER,
) -> list[tuple[object, object]]:
    first_turn: Final = _spend_log("chatcmpl-first", "session-blank-turn", "What is 2+2?", "Four.")
    follow_up: Final = {
        **_spend_log("chatcmpl-follow-up", "session-blank-turn", "", "Eight."),
        **stored_route,
        "proxy_server_request": {"input": blank_input, "model": "claude-bridge"},
    }
    result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
        "chatcmpl-follow-up",
        stored_turns=_stored_turns(first_turn, follow_up),
        empty_user_turn_text=empty_user_turn_text,
    )
    return _replayed_turns(result)


@pytest.mark.parametrize(
    "blank_input",
    (
        "",
        "   ",
        [{"role": "user", "content": "   "}],
        [{"role": "user", "content": [{"type": "input_text", "text": " \n"}]}],
    ),
    ids=("empty_input_string", "whitespace_input_string", "whitespace_string_item", "whitespace_text_block_item"),
)
@pytest.mark.parametrize(
    "stored_route",
    (_ROUTE_THAT_FILLS, _ARN_ROUTE_THAT_FILLS),
    ids=("stored_model_refuses_a_prefill", "stored_arn_priced_as_a_model_that_refuses_it"),
)
@pytest.mark.asyncio
async def test_a_stored_blank_user_turn_replays_the_placeholder_its_model_saw(
    stored_route: Mapping[str, str], blank_input: str | list[dict[str, object]]
) -> None:
    assert await _replay_of_a_blank_follow_up(stored_route, blank_input) == _FILLED_REPLAY


@pytest.mark.asyncio
async def test_a_stored_blank_user_turn_replays_as_sent_when_its_model_accepts_a_prefill() -> None:
    replay: Final = await _replay_of_a_blank_follow_up(
        _ROUTE_THAT_ACCEPTS_A_PREFILL, [{"role": "user", "content": "   "}]
    )

    assert replay == [("user", "What is 2+2?"), ("assistant", "Four."), ("user", "   "), ("assistant", "Eight.")]


@pytest.mark.parametrize(
    ("follow_up_route", "replayed_blank"),
    (
        ({"model": "gemini-3.5-flash", "custom_llm_provider": "gemini"}, "   "),
        (_ROUTE_THAT_FILLS, EMPTY_TEXT_PLACEHOLDER),
        (_ROUTE_THAT_ACCEPTS_A_PREFILL, EMPTY_TEXT_PLACEHOLDER),
        (
            {"model": "us.anthropic.claude-sonnet-4-5-20250929-v1:0", "custom_llm_provider": "bedrock"},
            EMPTY_TEXT_PLACEHOLDER,
        ),
    ),
    ids=(
        "follow_up_route_takes_blank_text",
        "follow_up_route_fills_blank_turns",
        "anthropic_follow_up_accepts_a_prefill",
        "converse_follow_up_accepts_a_prefill",
    ),
)
@pytest.mark.asyncio
async def test_a_stored_blank_user_turn_is_filled_only_when_the_follow_up_route_refuses_blank_text(
    follow_up_route: Mapping[str, str], replayed_blank: str
) -> None:
    first_turn: Final = _spend_log("chatcmpl-first", "session-blank-turn", "What is 2+2?", "Four.")
    follow_up: Final = {
        **_spend_log("chatcmpl-follow-up", "session-blank-turn", "", "Eight."),
        **_ROUTE_THAT_FILLS,
        "proxy_server_request": {"input": [{"role": "user", "content": "   "}], "model": "claude-bridge"},
    }

    request: Final = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
        previous_response_id="chatcmpl-follow-up",
        litellm_completion_request={**follow_up_route, "messages": [{"role": "user", "content": "Double it."}]},
        instructions=None,
        stored_turns=_stored_turns(first_turn, follow_up),
        request_input="Double it.",
    )

    assert _replayed_turns(ChatCompletionSession(messages=request["messages"], litellm_session_id=None)) == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        ("user", replayed_blank),
        ("assistant", "Eight."),
        ("user", "Double it."),
    ]


_STORED_REFERENCES: Final = [{"type": "tool_reference", "tool_name": "get_weather"}]


@pytest.mark.parametrize(
    ("follow_up_route", "replayed_output"),
    (
        ({"model": "claude-opus-5-5", "custom_llm_provider": "anthropic"}, _STORED_REFERENCES),
        ({"model": "gpt-5.6", "custom_llm_provider": "openai"}, json.dumps(_STORED_REFERENCES)),
        ({"model": "gemini-3.1-pro-preview", "custom_llm_provider": "vertex_ai"}, json.dumps(_STORED_REFERENCES)),
        ({"model": "my-batch-alias"}, json.dumps(_STORED_REFERENCES)),
    ),
    ids=(
        "anthropic_follow_up_replays_references",
        "openai_follow_up_replays_json",
        "vertex_follow_up_replays_json",
        "unresolved_alias_follow_up_replays_json",
    ),
)
@pytest.mark.asyncio
async def test_a_stored_tool_reference_output_replays_in_the_shape_the_follow_up_route_takes(
    follow_up_route: Mapping[str, str], replayed_output: object
) -> None:
    stored_turn: Final = {
        **_spend_log("chatcmpl-loaded-tools", "session-tool-references", "", "Loaded."),
        "proxy_server_request": {
            "input": [
                {"role": "user", "content": "Load the weather tools."},
                {"type": "function_call", "call_id": "call_replayed_refs", "name": "load_tools", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_replayed_refs", "output": _STORED_REFERENCES},
            ],
            "model": "claude-bridge",
        },
    }

    request: Final = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
        previous_response_id="chatcmpl-loaded-tools",
        litellm_completion_request={**follow_up_route, "messages": [{"role": "user", "content": "Weather in Paris?"}]},
        instructions=None,
        stored_turns=_stored_turns(stored_turn),
        request_input="Weather in Paris?",
    )

    replayed: Final = _replayed_turns(ChatCompletionSession(messages=request["messages"], litellm_session_id=None))
    assert [content for role, content in replayed if role == "tool"] == [replayed_output]


@pytest.mark.asyncio
async def test_stored_blank_user_items_that_inference_continues_replay_one_turn_each() -> None:
    replay: Final = await _replay_of_a_blank_follow_up(
        _ROUTE_THAT_FILLS, [{"role": "user", "content": ""}, {"role": "user", "content": "  "}], empty_user_turn_text=""
    )

    assert replay == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        ("user", ""),
        ("user", "  "),
        ("assistant", "Eight."),
    ]


@pytest.mark.asyncio
async def test_a_stored_turn_with_no_answer_replays_no_empty_user_turn() -> None:
    first_turn: Final = _spend_log("chatcmpl-first", "session-unanswered", "What is 2+2?", "Four.")
    unanswered: Final = {
        **_spend_log("chatcmpl-unanswered", "session-unanswered", "", ""),
        **_ROUTE_THAT_FILLS,
        "proxy_server_request": {"input": [{"role": "user", "content": None}], "model": "claude-bridge"},
        "response": {},
    }
    follow_up: Final = _spend_log("chatcmpl-follow-up", "session-unanswered", "And 3+3?", "Six.")

    result: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
        "chatcmpl-follow-up",
        stored_turns=_stored_turns(first_turn, unanswered, follow_up),
        empty_user_turn_text=EMPTY_TEXT_PLACEHOLDER,
    )

    assert _replayed_turns(result) == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        ("user", "And 3+3?"),
        ("assistant", "Six."),
    ]


def _gemini_response_id(response_id: str) -> str:
    return ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="gemini", model_id=None, response_id=response_id
    )


def _turn_stored_redacted(response_id: str, prompt: str) -> dict[str, object]:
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
        "request_id": response_id,
        "call_type": "aresponses",
        "session_id": "redacted-session",
        "proxy_server_request": stored_request,
        "response": _chat_completion_response(response_id, REDACTED_BY_LITELLM),
    }


def _turn_stored_in_full(response_id: str, turn_input: list[dict[str, str]], answer: str) -> dict[str, object]:
    return {
        "request_id": response_id,
        "call_type": "aresponses",
        "session_id": "redacted-session",
        "proxy_server_request": {"model": "gemini-bridge", "input": turn_input},
        "response": _chat_completion_response(response_id, answer),
    }


_NOTES_DATA_URL: Final = "data:text/plain;base64," + base64.b64encode(
    "".join(f"Note {number}: Project Heron ships on Friday.\n" for number in range(200)).encode()
).decode()
_PNG_DATA_URL: Final = "data:image/png;base64," + base64.b64encode(bytes(range(256)) * 12).decode()


def _bedrock_turn_stored_through_spend_logs(file_part: Mapping[str, object]) -> tuple[str, _StoredSpendLogs]:
    response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="bedrock", model_id=None, response_id="chatcmpl-notes-turn"
    )
    turn_input: Final = [
        {"role": "user", "content": [{"type": "input_text", "text": "When does Project Heron ship?"}, file_part]}
    ]
    with patch(
        "litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs",
        return_value=True,
    ):
        stored_request: Final = json.loads(
            _get_proxy_server_request_for_spend_logs_payload(
                metadata={},
                litellm_params={"proxy_server_request": {"body": {"model": "bedrock-bridge", "input": turn_input}}},
            )
        )
    return response_id, _StoredSpendLogs(
        (
            {
                "request_id": response_id,
                "call_type": "aresponses",
                "session_id": "notes-session",
                "proxy_server_request": stored_request,
                "response": _chat_completion_response(response_id, "Friday."),
            },
        )
    )


@pytest.mark.parametrize(
    "file_part",
    [
        pytest.param({"type": "input_file", "filename": "notes.txt", "file_data": _NOTES_DATA_URL}, id="input_file"),
        pytest.param({"type": "input_image", "image_url": _PNG_DATA_URL}, id="input_image"),
    ],
)
async def test_previous_response_on_bedrock_converse_after_a_file_spend_logs_stored_cut_answers_400(
    file_part: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id, stored = _bedrock_turn_stored_through_spend_logs(file_part)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock(
        assert_all_called=False
    ) as router:
        bedrock: Final = router.post(url__regex=r"https://bedrock-runtime\..*").mock(
            return_value=httpx.Response(200, json={})
        )
        with pytest.raises(litellm.BadRequestError, match="MAX_STRING_LENGTH_PROMPT_IN_DB") as refusal:
            await litellm.aresponses(
                model="bedrock/converse/us.anthropic.claude-sonnet-5-6",
                input="Which day was that again?",
                previous_response_id=response_id,
                aws_access_key_id="test-access-key-id",
                aws_secret_access_key="test-secret-access-key",
                aws_region_name="us-east-1",
                num_retries=0,
            )

    assert refusal.value.status_code == 400
    assert "previous_response_id" in refusal.value.message
    assert not bedrock.called

_CODE_WORD_TURN: Final = [{"role": "user", "content": "My code word is PLUM-42. Reply with OK only."}]


@pytest.mark.parametrize("redacted_turn", [0, 1], ids=["earlier_turn", "referenced_turn"])
async def test_previous_response_refuses_to_replay_turns_stored_redacted(
    redacted_turn: int, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids: Final = (_gemini_response_id("chatcmpl-turn-1"), _gemini_response_id("chatcmpl-turn-2"))
    stored: Final = _StoredSpendLogs(
        tuple(
            _turn_stored_redacted(response_id, "My code word is PLUM-42.")
            if index == redacted_turn
            else _turn_stored_in_full(response_id, _CODE_WORD_TURN, "OK")
            for index, response_id in enumerate(response_ids)
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError) as refusal:
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input="What is my code word?",
                previous_response_id=response_ids[1],
                api_key="test-gemini-key",
            )

    assert not route.called
    assert (refusal.value.param, refusal.value.code) == ("previous_response_id", "previous_response_not_found")
    assert response_ids[1] in refusal.value.message


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_refuses_to_replay_a_redacted_turn_kept_in_cold_storage(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _StoredSpendLogs(
        (_kept_in_cold_storage(_turn_stored_redacted(response_id, "My code word is PLUM-42."), stored_request),)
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


_CODE_WORD_LOOKUP: Final = {
    "type": "function_call",
    "call_id": "call_code_word",
    "name": "read_code_word",
    "arguments": "{}",
}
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
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _StoredSpendLogs((_turn_stored_redacted(response_id, "My code word is PLUM-42."),))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed") as refusal:
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=follow_up_input,
                previous_response_id=response_id,
                api_key="test-gemini-key",
            )

    assert not route.called
    assert refusal.value.param == "previous_response_id"


@pytest.mark.parametrize(
    "resent_history",
    [
        [
            *_CODE_WORD_TURN,
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What is my code word?"},
        ],
        [{"role": "user", "content": "Look up my code word."}, _CODE_WORD_LOOKUP, _CODE_WORD_RESULT],
    ],
    ids=["assistant_reply", "tool_call"],
)
async def test_previous_response_on_turns_stored_redacted_answers_from_the_history_resent_in_input(
    resent_history: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _StoredSpendLogs((_turn_stored_redacted(response_id, "My code word is PLUM-42."),))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=resent_history,
            previous_response_id=response_id,
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


_TOKYO_REPLY: Final = [{"role": "assistant", "content": "Day 1: Asakusa."}]
_CODE_WORD_QUESTION: Final = [{"role": "user", "content": "What is my code word?"}]
_FEW_SHOT_INPUT: Final = [{"role": "user", "content": "Plan a Tokyo trip."}, *_TOKYO_REPLY, *_CODE_WORD_QUESTION]


def _two_turns_with_redacted(*redacted_turns: int) -> tuple[tuple[str, str], _StoredSpendLogs]:
    response_ids: Final = (_gemini_response_id("chatcmpl-turn-1"), _gemini_response_id("chatcmpl-turn-2"))
    return response_ids, _StoredSpendLogs(
        tuple(
            _turn_stored_redacted(response_id, "My code word is PLUM-42.")
            if index in redacted_turns
            else _turn_stored_in_full(response_id, _CODE_WORD_TURN, "OK")
            for index, response_id in enumerate(response_ids)
        )
    )


@pytest.mark.parametrize("redacted_turns", [(1,), (0, 1)], ids=["later_turn", "both_turns"])
async def test_previous_response_on_turns_stored_redacted_refuses_input_with_fewer_replies_than_the_stored_turns(
    redacted_turns: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids, stored = _two_turns_with_redacted(*redacted_turns)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=_FEW_SHOT_INPUT,
                previous_response_id=response_ids[1],
                api_key="test-gemini-key",
            )

    assert not route.called


async def test_previous_response_on_turns_stored_redacted_refuses_one_reply_split_by_a_hosted_tool_search(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids, stored = _two_turns_with_redacted(0, 1)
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
                previous_response_id=response_ids[1],
                api_key="test-gemini-key",
            )

    assert not route.called


async def test_previous_response_on_turns_stored_redacted_answers_two_replies_split_by_a_client_tool_search(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids, stored = _two_turns_with_redacted(0, 1)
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
            previous_response_id=response_ids[1],
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_previous_response_on_two_turns_stored_redacted_answers_from_both_turns_resent_in_input(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids, stored = _two_turns_with_redacted(0, 1)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=[*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT],
            previous_response_id=response_ids[1],
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


def _stored_resend_after(first_turn: Mapping[str, object]) -> tuple[str, _StoredSpendLogs]:
    resend_id: Final = _gemini_response_id("chatcmpl-turn-2")
    resent_conversation: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:1]]
    return resend_id, _StoredSpendLogs(
        (dict(first_turn), _turn_stored_in_full(resend_id, resent_conversation, "Day 1: Asakusa."))
    )


async def test_previous_response_replays_from_a_stored_turn_that_resent_the_conversation_over_redacted_turns(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    resend_id, stored = _stored_resend_after(
        _turn_stored_redacted(_gemini_response_id("chatcmpl-turn-1"), "My code word is PLUM-42.")
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=resend_id,
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_previous_response_keeps_replaying_full_turns_before_a_stored_resend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    resend_id, stored = _stored_resend_after(
        _turn_stored_in_full(_gemini_response_id("chatcmpl-turn-1"), _CODE_WORD_TURN, "Noted, PLUM-42.")
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=resend_id,
            api_key="test-gemini-key",
        )

    assert "Noted, PLUM-42." in route.calls.last.request.content.decode()


async def test_previous_response_keeps_earlier_developer_messages_when_replaying_from_a_stored_resend(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids: Final = tuple(map(_gemini_response_id, ("chatcmpl-turn-1", "chatcmpl-turn-2", "chatcmpl-turn-3")))
    developer_message: Final = {"role": "developer", "content": "Answer in French."}
    resent_conversation: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:2]]
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_in_full(response_ids[0], [developer_message, *_CODE_WORD_TURN], "OK"),
            _turn_stored_redacted(response_ids[1], "Plan a Tokyo trip."),
            _turn_stored_in_full(response_ids[2], [*resent_conversation, *_CODE_WORD_QUESTION], "PLUM-42"),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="Thanks.",
            previous_response_id=response_ids[2],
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


def _redacted_turn_after_a_stored_resend(earlier_redacted_turns: int) -> tuple[str, _StoredSpendLogs]:
    redacted_id: Final = _gemini_response_id("chatcmpl-turn-3")
    return redacted_id, _StoredSpendLogs(
        (
            *(
                _turn_stored_redacted(_gemini_response_id(f"chatcmpl-turn-0-{index}"), "My code word is PLUM-42.")
                for index in range(earlier_redacted_turns)
            ),
            _turn_stored_in_full(_gemini_response_id("chatcmpl-turn-2"), _RESENT_CONVERSATION, "Day 1: Asakusa."),
            _turn_stored_redacted(redacted_id, "What should I pack?"),
        )
    )


@pytest.mark.parametrize("earlier_redacted_turns", [1, 0], ids=["after_redacted_turns", "as_the_first_turn"])
async def test_previous_response_refuses_a_resend_that_drops_exchanges_a_stored_turn_resent(
    earlier_redacted_turns: int, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id, stored = _redacted_turn_after_a_stored_resend(earlier_redacted_turns)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input=_RESEND_OF_THE_LAST_TWO_EXCHANGES,
                previous_response_id=response_id,
                api_key="test-gemini-key",
            )

    assert not route.called


async def test_previous_response_answers_from_a_resend_holding_the_exchanges_a_stored_turn_resent(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id, stored = _redacted_turn_after_a_stored_resend(1)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=[*_RESENT_CONVERSATION, *_RESEND_OF_THE_LAST_TWO_EXCHANGES[1:]],
            previous_response_id=response_id,
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_previous_response_replays_from_a_stored_resend_whose_replies_a_client_tool_search_split(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_ids: Final = tuple(map(_gemini_response_id, ("chatcmpl-turn-1", "chatcmpl-turn-2", "chatcmpl-turn-3")))
    client_search: Final = {"call_id": "search_1", "execution": "client", "status": "completed"}
    resent_conversation: Final = [
        {"role": "user", "content": "My code word is PLUM-42. Search my notes, then reply with OK only."},
        {"role": "assistant", "content": "Searching."},
        {"type": "tool_search_call", "id": "tsc_1", **client_search},
        {"type": "tool_search_output", "id": "tso_1", **client_search},
        {"role": "assistant", "content": "OK"},
        *_FEW_SHOT_INPUT[:1],
    ]
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_redacted(response_ids[0], "My code word is PLUM-42."),
            _turn_stored_redacted(response_ids[1], "Search my notes."),
            _turn_stored_in_full(response_ids[2], resent_conversation, "Day 1: Asakusa."),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=response_ids[2],
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


@pytest.mark.parametrize("stored_request", STORED_ROWS)
async def test_previous_response_replays_from_a_resend_kept_in_cold_storage_over_a_redacted_turn(
    monkeypatch: pytest.MonkeyPatch, stored_request: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "s3_v2")
    response_ids: Final = tuple(map(_gemini_response_id, ("chatcmpl-turn-1", "chatcmpl-turn-2", "chatcmpl-turn-3")))
    developer_message: Final = {"role": "developer", "content": "Answer in French."}
    resent_conversation: Final = [*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:2]]
    cold_objects: Final = MappingProxyType(
        {
            "cold/turn-1.json": {"messages": [developer_message, {"role": "user", "content": "Hi."}]},
            "cold/turn-2.json": dict(redacted_standard_logging_payload({"messages": _FEW_SHOT_INPUT[:1]})),
            "cold/turn-3.json": {"messages": [*resent_conversation, *_CODE_WORD_QUESTION]},
        }
    )
    stored: Final = _StoredSpendLogs(
        (
            _kept_in_cold_storage(
                _turn_stored_in_full(response_ids[0], [], "Bonjour."), stored_request, "cold/turn-1.json"
            ),
            _kept_in_cold_storage(
                _turn_stored_redacted(response_ids[1], "Plan a Tokyo trip."), stored_request, "cold/turn-2.json"
            ),
            _kept_in_cold_storage(
                _turn_stored_in_full(response_ids[2], [], "PLUM-42"), stored_request, "cold/turn-3.json"
            ),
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
            previous_response_id=response_ids[2],
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42. Reply with OK only." in sent_body
    assert "Answer in French." in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


async def test_cold_storage_resend_over_a_redacted_turn_replays_a_long_call_under_the_shortened_name():
    developer_message: Final = {"role": "developer", "content": "Answer in French."}
    redacted_turn: Final = _turn_stored_redacted(_gemini_response_id("chatcmpl-turn-2"), "Plan a Tokyo trip.")
    redacted_request: Final = redacted_turn["proxy_server_request"]
    assert isinstance(redacted_request, dict)
    resent_conversation: Final = (*_CODE_WORD_TURN, {"role": "assistant", "content": "OK"}, *_FEW_SHOT_INPUT[:2])

    session: Final = await ResponsesSessionHandler.get_chat_completion_message_history_for_previous_response_id(
        "long-function-turn",
        stored_turns=StoredTurns(
            spend_logs=(
                _turn_stored_in_full(_gemini_response_id("chatcmpl-turn-1"), [developer_message], "Bonjour."),
                redacted_turn,
                _kept_in_cold_storage(_long_function_call_turn()),
            ),
            proxy_server_requests=(
                {"model": "gemini-bridge", "input": [developer_message]},
                redacted_request,
                _cold_storage_object(truncate_tool_name(LONG_FUNCTION), resent_conversation),
            ),
        ),
    )
    replayed: Final = session["messages"][-1]

    assert _replayed_turns(session)[0] == ("developer", "Answer in French.")
    assert isinstance(replayed, Message)
    assert [str(tool_call.function.name) for tool_call in replayed.tool_calls or []] == [
        truncate_tool_name(LONG_FUNCTION)
    ]


async def test_previous_response_refusal_is_not_rerun_for_num_retries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _StoredSpendLogs((_turn_stored_redacted(response_id, "My code word is PLUM-42."),))

    async def refused_follow_up(num_retries: int) -> None:
        with pytest.raises(litellm.BadRequestError, match="cannot be replayed"):
            await litellm.aresponses(
                model="gemini/gemini-3.5-flash",
                input="What is my code word?",
                previous_response_id=response_id,
                api_key="test-gemini-key",
                num_retries=num_retries,
            )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await refused_follow_up(num_retries=0)
        lookups_for_one_try: Final = stored.lookups
        await refused_follow_up(num_retries=2)

    assert not route.called
    assert stored.lookups == 2 * lookups_for_one_try


_OPENAI_RESPONSES_URL: Final = "https://api.openai.com/v1/responses"


async def test_previous_response_refusal_does_not_fall_back_to_another_model_group(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _StoredSpendLogs((_turn_stored_redacted(response_id, "My code word is PLUM-42."),))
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
            await router.aresponses(model="bridged", input="What is my code word?", previous_response_id=response_id)

    assert not bridged_route.called
    assert not native_route.called
    assert (refusal.value.param, refusal.value.code) == ("previous_response_id", "previous_response_not_found")


async def test_previous_response_refusal_does_not_cool_down_the_deployment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    stored: Final = _StoredSpendLogs((_turn_stored_redacted(response_id, "My code word is PLUM-42."),))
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
                    model="bridged", input="What is my code word?", previous_response_id=response_id
                )
        await router.aresponses(model="bridged", input="Plan a Tokyo trip.")

    assert bridged_route.call_count == 1
    assert not native_route.called


async def test_previous_response_replays_a_turn_whose_own_messages_field_holds_the_redaction_marker(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_id: Final = _gemini_response_id("chatcmpl-turn-1")
    turn_with_marker_field: Final = {
        **_turn_stored_in_full(response_id, _CODE_WORD_TURN, "OK"),
        "proxy_server_request": {
            "model": "gemini-bridge",
            "input": _CODE_WORD_TURN,
            "messages": [{"role": "user", "content": REDACTED_BY_LITELLM}],
        },
    }
    stored: Final = _StoredSpendLogs((turn_with_marker_field,))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input="What is my code word?",
            previous_response_id=response_id,
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert "PLUM-42" in sent_body


_SUMMARY_TEXT: Final = "Turn one planned Tokyo."


def _input_with_summary(question: str) -> list[dict[str, str]]:
    return [
        {
            "type": "compaction",
            "id": "cmp_1",
            "encrypted_content": json.dumps({"type": "compaction", "content": _SUMMARY_TEXT}),
        },
        {"role": "user", "content": question},
    ]


@pytest.mark.parametrize(
    "turns_after_the_redacted_one, follow_up_input",
    [
        pytest.param((), _input_with_summary("And Osaka?"), id="follow_up_sends_a_compaction_item"),
        pytest.param(
            (_turn_stored_in_full(_gemini_response_id("chatcmpl-turn-2"), _input_with_summary("Hi."), "Hello."),),
            "And Osaka?",
            id="later_stored_turn_sent_a_compaction_item",
        ),
    ],
)
async def test_previous_response_replays_past_a_redacted_turn_a_compaction_summary_stands_in_for(
    turns_after_the_redacted_one: tuple[dict[str, object], ...],
    follow_up_input: str | list[dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    redacted_turn: Final = _turn_stored_redacted(_gemini_response_id("chatcmpl-turn-1"), "Plan a Tokyo trip.")
    stored_turns: Final = (redacted_turn, *turns_after_the_redacted_one)
    stored: Final = _StoredSpendLogs(stored_turns)

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=follow_up_input,
            previous_response_id=str(stored_turns[-1]["request_id"]),
            api_key="test-gemini-key",
        )
        sent_body: Final = route.calls.last.request.content.decode()

    assert _SUMMARY_TEXT in sent_body
    assert REDACTED_BY_LITELLM not in sent_body


EMPTY_PATCH_TOOL: Final = {"type": "custom", "name": "apply_patch", "description": "Apply a patch"}


def _stored_empty_patch_call_turn(
    response_id: str, placement: Callable[[Mapping[str, object]], SentTools]
) -> dict[str, object]:
    sent: Final = placement(EMPTY_PATCH_TOOL)
    return {
        "request_id": response_id,
        "call_type": "aresponses",
        "session_id": "long-member-session",
        "proxy_server_request": {
            "input": [*sent.stored_input, {"role": "user", "content": "Patch it"}],
            "model": "gemini-flash",
            "tools": sent.tools,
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
                                "id": "call_empty_patch",
                                "type": "function",
                                "function": {"name": "apply_patch", "arguments": ""},
                            }
                        ],
                    },
                }
            ],
        },
    }


async def _empty_patch_call_arguments_sent_to_gemini(stored: _StoredSpendLogs, sent: SentTools) -> list[object]:
    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)), respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        await litellm.aresponses(
            model="gemini/gemini-3.5-flash",
            input=[*sent.next_input, {"role": "user", "content": "Go on"}],
            previous_response_id=_long_member_response_id(),
            tools=sent.tools,
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    parts: Final = chain.from_iterable(turn["parts"] for turn in sent_body["contents"])
    return [
        part["function_call"]["args"]
        for part in parts
        if "function_call" in part and part["function_call"]["name"] == "apply_patch"
    ]


@SENT_TOOL_PLACEMENTS
async def test_previous_response_replays_an_empty_custom_call_with_its_content_wrapper_wherever_the_tool_was_declared(
    monkeypatch: pytest.MonkeyPatch, placement: Callable[[Mapping[str, object]], SentTools]
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _StoredSpendLogs((_stored_empty_patch_call_turn(_long_member_response_id(), placement),))

    sent_arguments: Final = await _empty_patch_call_arguments_sent_to_gemini(stored, placement(EMPTY_PATCH_TOOL))

    assert sent_arguments == [{"content": ""}]


async def test_previous_response_replays_an_empty_custom_call_whose_tool_an_earlier_turn_searched_for(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored: Final = _StoredSpendLogs(
        (
            _client_tool_search_turn("client-tool-search-turn", "search_1", EMPTY_PATCH_TOOL),
            _stored_empty_patch_call_turn(_long_member_response_id(), _searched_on_client_earlier),
        )
    )

    sent_arguments: Final = await _empty_patch_call_arguments_sent_to_gemini(
        stored, _searched_on_client_earlier(EMPTY_PATCH_TOOL)
    )

    assert sent_arguments == [{"content": ""}]


@pytest.mark.parametrize(
    ("stored_tools", "kept_blocks"),
    [
        pytest.param(
            [{"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}],
            1,
            id="remote_mcp_offered",
        ),
        pytest.param([], 2, id="client_tools_only"),
    ],
)
def test_a_stored_turn_that_offered_remote_mcp_replays_only_its_newest_thinking_block(
    stored_tools: list[dict[str, object]], kept_blocks: int
) -> None:
    """Claude returns no item for a remote MCP step, so a previous_response_id turn knows of it only from its tools."""
    blocks: Final = [
        {"type": "thinking", "thinking": "", "signature": "sig-before-mcp"},
        {"type": "thinking", "thinking": "", "signature": "sig-after-mcp"},
    ]
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={
            "response": {
                "object": "response",
                "id": "resp_stored",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                    {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                ],
            }
        },
        proxy_server_request_dict={
            "input": [{"role": "user", "content": "Read the wiki, then record the result."}],
            "tools": [*stored_tools, {"type": "function", "name": "record_result", "parameters": {"type": "object"}}],
        },
        chat_completion_message_history=[],
    )

    assistants: Final = [message for message in history if message["role"] == "assistant"]
    assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]
    assert [len(message["tool_calls"]) for message in assistants] == [1]


_REMOTE_MCP_TOOL: Final = {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}


@pytest.mark.parametrize(
    ("stored_tools", "stored_input_items", "kept_blocks"),
    [
        pytest.param([_REMOTE_MCP_TOOL], [], 1, id="remote_mcp_offered"),
        pytest.param(
            [], [{"type": "additional_tools", "tools": [_REMOTE_MCP_TOOL]}], 1, id="remote_mcp_in_additional_tools"
        ),
        pytest.param([], [], 2, id="client_tools_only"),
    ],
)
def test_a_stored_chat_reply_that_offered_remote_mcp_replays_only_its_newest_thinking_block(
    stored_tools: list[dict[str, object]], stored_input_items: list[dict[str, object]], kept_blocks: int
) -> None:
    """The spend log keeps the reply as a chat completion whose thinking blocks lost the MCP step between them."""
    blocks: Final = [
        {"type": "thinking", "thinking": "Read the wiki first.", "signature": "sig-before-mcp"},
        {"type": "thinking", "thinking": "Now record it.", "signature": "sig-after-mcp"},
    ]
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={
            "response": {
                "id": "chatcmpl-stored",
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
                                    "function": {"name": "record_result", "arguments": "{}"},
                                }
                            ],
                            "thinking_blocks": blocks,
                            "provider_specific_fields": {"thinking_blocks": blocks},
                        },
                    }
                ],
            }
        },
        proxy_server_request_dict={
            "input": [{"role": "user", "content": "Read the wiki, then record the result."}, *stored_input_items],
            "tools": [*stored_tools, {"type": "function", "name": "record_result", "parameters": {"type": "object"}}],
        },
        chat_completion_message_history=[],
    )

    assistants: Final = [message for message in history if message["role"] == "assistant"]
    assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]
    assert [message["provider_specific_fields"]["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]


def _claude_thinking(signature: str) -> dict[str, object]:
    return {"type": "thinking", "thinking": "", "signature": signature}


def _claude_bash(step: str, command: str) -> dict[str, object]:
    return {
        "type": "server_tool_use",
        "id": f"srvtoolu_{step}",
        "name": "bash_code_execution",
        "input": {"command": command},
    }


def _claude_bash_result(step: str, stdout: str) -> dict[str, object]:
    return {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": f"srvtoolu_{step}",
        "content": {
            "type": "bash_code_execution_result",
            "stdout": stdout,
            "stderr": "",
            "return_code": 0,
            "content": [],
        },
    }


_CLAUDE_INVENTORY_LOOKUP: Final = {
    "type": "tool_use",
    "id": "toolu_inventory",
    "name": "get_inventory",
    "input": {"sku": "SKU-3379"},
}
_CLAUDE_FOLLOW_UP_ANSWER: Final = ({"type": "text", "text": "42 in stock."},)
_CLAUDE_CONTAINER: Final = {"id": "container_calc", "expires_at": "2026-12-24T00:00:00Z"}


def _claude_stream(written: Sequence[Mapping[str, object]], stop_reason: str) -> bytes:
    def block_events(index: int, block: Mapping[str, object]) -> tuple[dict[str, object], ...]:
        match block:
            case {"type": "thinking", "signature": signature}:
                start: Mapping[str, object] = {"type": "thinking", "thinking": "", "signature": ""}
                deltas: tuple[dict[str, object], ...] = ({"type": "signature_delta", "signature": signature},)
            case {"type": "text", "text": text}:
                start = {"type": "text", "text": ""}
                deltas = ({"type": "text_delta", "text": text},)
            case {"type": "tool_use" | "server_tool_use", "input": tool_input}:
                start = {**block, "input": {}}
                deltas = ({"type": "input_json_delta", "partial_json": json.dumps(tool_input)},)
            case _:
                start = block
                deltas = ()
        return (
            {"type": "content_block_start", "index": index, "content_block": dict(start)},
            *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
            {"type": "content_block_stop", "index": index},
        )

    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_code_execution",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": [],
                "usage": {"input_tokens": 40, "output_tokens": 1},
            },
        },
        *chain.from_iterable(block_events(index, block) for index, block in enumerate(written)),
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None, "container": _CLAUDE_CONTAINER},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    )
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


class _ScriptedClaudeConversation:
    """Claude writes ``first_turn``, then answers every later request with ``follow_up``."""

    def __init__(
        self,
        first_turn: Sequence[Mapping[str, object]],
        follow_up: Sequence[Mapping[str, object]] = _CLAUDE_FOLLOW_UP_ANSWER,
    ) -> None:
        self._first_turn: Final = first_turn
        self._follow_up: Final = follow_up
        self.request_bodies: tuple[dict[str, object], ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        written: Final = self._follow_up if self.request_bodies else self._first_turn
        stop_reason: Final = "end_turn" if self.request_bodies else "tool_use"
        self.request_bodies = (*self.request_bodies, body)
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_claude_stream(written, stop_reason),
                headers={"content-type": "text/event-stream"},
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_code_execution",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": list(written),
                "container": _CLAUDE_CONTAINER,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 40, "output_tokens": 30},
            },
            request=request,
        )


class _LoggedTurns(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[Mapping[str, object], ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.logged = (*self.logged, kwargs)

    async def turn(self, index: int) -> Mapping[str, object]:
        for _ in range(200):
            if len(self.logged) > index:
                return self.logged[index]
            await asyncio.sleep(0.05)
        raise AssertionError(f"turn {index + 1} was never logged")


async def _completed(response: object) -> ResponsesAPIResponse:
    if isinstance(response, ResponsesAPIResponse):
        return response
    events: Final = [event async for event in cast(AsyncIterator[ResponsesAPIStreamingResponse], response)]
    return next(event.response for event in events if event.type == "response.completed")


def _turn_stored_like_the_proxy(
    logged: Mapping[str, object], request_body: Mapping[str, object], reply: ResponsesAPIResponse | None = None
) -> dict[str, object]:
    logged_payload: Final = cast(StandardLoggingPayload, logged["standard_logging_object"])
    payload: Final = (
        logged_payload
        if reply is None
        else cast(
            StandardLoggingPayload, {**logged_payload, "response": reply.model_dump(mode="json", exclude_none=True)}
        )
    )
    with patch(
        "litellm.proxy.spend_tracking.spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs",
        return_value=True,
    ):
        response: Final = json.loads(_get_response_for_spend_logs_payload(payload, dict(logged)))
        proxy_server_request: Final = json.loads(
            _get_proxy_server_request_for_spend_logs_payload(
                metadata={}, litellm_params={"proxy_server_request": {"body": dict(request_body)}}, kwargs={}
            )
        )
    return {
        "request_id": payload["id"],
        "call_type": "aresponses",
        "session_id": "code-execution-session",
        "custom_llm_provider": payload.get("custom_llm_provider"),
        "model_id": payload.get("model_id"),
        "proxy_server_request": proxy_server_request,
        "response": response,
    }


_CODE_RUN_BEFORE_THINKING: Final = (
    _claude_bash("calc", "echo $((37 * 91 + 12))"),
    _claude_bash_result("calc", "3379\n"),
    _claude_thinking("sig-check"),
    _CLAUDE_INVENTORY_LOOKUP,
)
_PARALLEL_CODE_RUNS: Final = (
    _claude_thinking("sig-plan"),
    _claude_bash("first", "python3 -c 'print(17**5 % 1000)'"),
    _claude_bash("second", "python3 -c 'print(23**4 % 997)'"),
    _claude_bash_result("first", "857\n"),
    _claude_bash_result("second", "717\n"),
    _claude_thinking("sig-check"),
    _CLAUDE_INVENTORY_LOOKUP,
)
_CODE_EXECUTION_REQUEST: Final = MappingProxyType(
    {
        "model": "anthropic/claude-opus-5-6",
        "tools": [
            {"type": "code_execution_20250825", "name": "code_execution"},
            {"type": "function", "name": "get_inventory", "parameters": {"type": "object", "properties": {}}},
        ],
        "reasoning": {"effort": "high"},
    }
)
_COMPUTE_THEN_LOOK_UP: Final = (
    {"role": "user", "content": "Compute 37 * 91 + 12 with code, then look up SKU-<result>."},
)
_INVENTORY_COUNT: Final = {"type": "function_call_output", "call_id": "toolu_inventory", "output": "42 units"}
_CODE_RUN_BETWEEN_TEXTS: Final = (
    {"type": "text", "text": "Let me compute it. "},
    _claude_bash("calc", "echo $((37 * 91 + 12))"),
    _claude_bash_result("calc", "3379\n"),
    _claude_thinking("sig-check"),
    {"type": "text", "text": "Looking up SKU-3379."},
    _CLAUDE_INVENTORY_LOOKUP,
)
_CODE_RUN_THEN_A_TEXT_ANSWER: Final = (
    _claude_thinking("sig-plan"),
    _claude_bash("calc", "echo $((37 * 91 + 12))"),
    _claude_bash_result("calc", "3379\n"),
    _claude_thinking("sig-check"),
    {"type": "text", "text": "It is 3379."},
)
_CODE_EXECUTION_TURNS: Final = (
    pytest.param(_CODE_RUN_BEFORE_THINKING, id="code-run-before-thinking"),
    pytest.param(_PARALLEL_CODE_RUNS, id="parallel-code-runs"),
    pytest.param(_CODE_RUN_BETWEEN_TEXTS, id="code-run-between-texts"),
)


def _scripted_transport(server: _ScriptedClaudeConversation, stream: bool) -> dict[str, object]:
    return {
        "api_key": "anthropic-test-key",
        "client": AsyncHTTPHandler(transport=httpx.MockTransport(server)),
        "stream": stream,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_as_responses_output", [False, True], ids=["stored_as_chat", "stored_as_responses"])
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("written", _CODE_EXECUTION_TURNS)
async def test_a_previous_response_id_turn_resends_claude_code_steps_where_claude_wrote_them(
    written: tuple[dict[str, object], ...],
    stream: bool,
    stored_as_responses_output: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude signs each thinking block over the code steps before it, and the stored reply is all a follow-up resends."""
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(written)
    transport: Final = _scripted_transport(server, stream)

    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_like_the_proxy(
                await logged_turns.turn(0),
                {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)},
                first if stored_as_responses_output else None,
            ),
        )
    )
    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[_INVENTORY_COUNT], previous_response_id=first.id, **_CODE_EXECUTION_REQUEST, **transport
            )
        )

    resent: Final = server.request_bodies[1]["messages"]
    assert isinstance(resent, list)
    assert resent[1] == {"role": "assistant", "content": list(written)}, json.dumps(resent[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("written", _CODE_EXECUTION_TURNS)
async def test_a_previous_response_id_turn_resends_code_steps_a_stored_input_carried_where_claude_wrote_them(
    written: tuple[dict[str, object], ...], stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client that resent Claude's output once and then continues by id leaves those code steps in a stored input."""
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(written)
    transport: Final = _scripted_transport(server, stream)
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    resent_input: Final = [
        *_COMPUTE_THEN_LOOK_UP,
        *(item.model_dump(exclude_none=True) for item in first.output),
        _INVENTORY_COUNT,
    ]
    second: Final = await _completed(
        await litellm.aresponses(input=resent_input, **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (_turn_stored_like_the_proxy(await logged_turns.turn(1), {**_CODE_EXECUTION_REQUEST, "input": resent_input}),)
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[{"role": "user", "content": "Thanks."}],
                previous_response_id=second.id,
                **_CODE_EXECUTION_REQUEST,
                **transport,
            )
        )

    continued: Final = server.request_bodies[2]["messages"]
    assert isinstance(continued, list)
    assert continued[1] == {"role": "assistant", "content": list(written)}, json.dumps(continued[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_as_responses_output", [False, True], ids=["stored_as_chat", "stored_as_responses"])
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_a_previous_response_id_turn_keeps_every_thinking_block_of_a_code_run_answered_in_text(
    stream: bool, stored_as_responses_output: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text answer whose thinking blocks sit between code steps records each block's place."""
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(_CODE_RUN_THEN_A_TEXT_ANSWER)
    transport: Final = _scripted_transport(server, stream)
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_like_the_proxy(
                await logged_turns.turn(0),
                {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)},
                first if stored_as_responses_output else None,
            ),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[{"role": "user", "content": "Thanks."}],
                previous_response_id=first.id,
                **_CODE_EXECUTION_REQUEST,
                **transport,
            )
        )

    assert server.request_bodies[1]["messages"][1] == {"role": "assistant", "content": list(_CODE_RUN_THEN_A_TEXT_ANSWER)}


_SCRIPT_WRITTEN_THEN_RUN: Final = (
    {
        "type": "server_tool_use",
        "id": "srvtoolu_write",
        "name": "text_editor_code_execution",
        "input": {"command": "create", "path": "/tmp/calc.py", "file_text": "print(37 * 91 + 12)\n"},
    },
    {
        "type": "text_editor_code_execution_tool_result",
        "tool_use_id": "srvtoolu_write",
        "content": {"type": "text_editor_code_execution_create_result", "is_file_update": False},
    },
    _claude_bash("run", "python3 /tmp/calc.py"),
    _claude_bash_result("run", "3379\n"),
    _claude_thinking("sig-check"),
    _CLAUDE_INVENTORY_LOOKUP,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_a_previous_response_id_turn_after_finished_code_runs_gets_a_new_container(
    stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(_SCRIPT_WRITTEN_THEN_RUN)
    transport: Final = _scripted_transport(server, stream)
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_like_the_proxy(
                await logged_turns.turn(0), {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)}
            ),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[_INVENTORY_COUNT], previous_response_id=first.id, **_CODE_EXECUTION_REQUEST, **transport
            )
        )

    assert server.request_bodies[1].get("container") is None


_DEPLOYMENT_A: Final = MappingProxyType({"litellm_metadata": {"model_info": {"id": "claude-deployment-a"}}})
_SCRIPT_WRITTEN_THEN_A_RUN_BESIDE_THE_LOOKUP: Final = (
    *_SCRIPT_WRITTEN_THEN_RUN[:-1],
    _claude_bash("again", "python3 /tmp/calc.py"),
    _SCRIPT_WRITTEN_THEN_RUN[-1],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_as_responses_output", [False, True], ids=["stored_as_chat", "stored_as_responses"])
@pytest.mark.parametrize(
    ("follow_up_deployment", "sent_container"),
    [
        pytest.param(_DEPLOYMENT_A, "container_calc", id="the-deployment-that-ran-the-code"),
        pytest.param(
            MappingProxyType({"litellm_metadata": {"model_info": {"id": "claude-deployment-b"}}}),
            None,
            id="another-deployment-of-the-provider",
        ),
        pytest.param(
            MappingProxyType(
                {
                    "model": "azure_ai/claude-opus-5-6",
                    "api_base": "https://claude-test.services.ai.azure.com/anthropic",
                    "litellm_metadata": {"model_info": {"id": "claude-deployment-a"}},
                }
            ),
            None,
            id="another-provider",
        ),
    ],
)
async def test_a_previous_response_id_turn_names_a_container_only_to_the_deployment_that_issued_it(
    follow_up_deployment: Mapping[str, object],
    sent_container: str | None,
    stored_as_responses_output: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(_SCRIPT_WRITTEN_THEN_A_RUN_BESIDE_THE_LOOKUP)
    transport: Final = _scripted_transport(server, False)
    first: Final = await _completed(
        await litellm.aresponses(
            input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport, **_DEPLOYMENT_A
        )
    )
    stored_turn: Final = _turn_stored_like_the_proxy(
        await logged_turns.turn(0),
        {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)},
        first if stored_as_responses_output else None,
    )
    stored: Final = _StoredSpendLogs(({**stored_turn, "model_id": "claude-deployment-a"},))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[_INVENTORY_COUNT],
                previous_response_id=first.id,
                **{**_CODE_EXECUTION_REQUEST, **transport, **follow_up_deployment},
            )
        )

    assert server.request_bodies[1].get("container") == sent_container


_CODE_RUN_CALLING_THE_LOOKUP: Final = (
    {
        "type": "server_tool_use",
        "id": "srvtoolu_calc",
        "name": "code_execution",
        "input": {"code": "print(get_inventory(sku='SKU-3379'))"},
    },
    {**_CLAUDE_INVENTORY_LOOKUP, "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_calc"}},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("follow_up_deployment", "sent_container"),
    [
        pytest.param(_DEPLOYMENT_A, "container_calc", id="the-deployment-running-the-code"),
        pytest.param(
            MappingProxyType({"litellm_metadata": {"model_info": {"id": "claude-deployment-b"}}}),
            None,
            id="another-deployment-of-the-provider",
        ),
    ],
)
async def test_a_previous_response_id_turn_answering_a_running_code_call_names_its_container(
    follow_up_deployment: Mapping[str, object], sent_container: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude's code run waits on the client's tool result, and only the container running it can take that result."""
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(_CODE_RUN_CALLING_THE_LOOKUP)
    transport: Final = _scripted_transport(server, False)
    request: Final = {
        **_CODE_EXECUTION_REQUEST,
        "tools": [{"type": "code_execution_20260120", "name": "code_execution"}, _CODE_EXECUTION_REQUEST["tools"][1]],
    }
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **request, **transport, **_DEPLOYMENT_A)
    )
    stored_turn: Final = _turn_stored_like_the_proxy(
        await logged_turns.turn(0), {**request, "input": list(_COMPUTE_THEN_LOOK_UP)}
    )
    stored: Final = _StoredSpendLogs(({**stored_turn, "model_id": "claude-deployment-a"},))

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[_INVENTORY_COUNT],
                previous_response_id=first.id,
                **{**request, **transport, **follow_up_deployment},
            )
        )

    assert server.request_bodies[1]["messages"][1] == {"role": "assistant", "content": list(_CODE_RUN_CALLING_THE_LOOKUP)}
    assert server.request_bodies[1].get("container") == sent_container


_CODE_CALL_BESIDE_A_CLIENT_CALL: Final = (
    _claude_thinking("sig-plan"),
    {"type": "text", "text": "SKU-63. Running both at once. "},
    _claude_bash("note", "echo SKU-63 > /tmp/qa_sku.txt && cat /tmp/qa_sku.txt"),
    _CLAUDE_INVENTORY_LOOKUP,
)
_CODE_CALL_AFTER_A_CLIENT_CALL: Final = (
    *_CODE_CALL_BESIDE_A_CLIENT_CALL[:2],
    _CLAUDE_INVENTORY_LOOKUP,
    _CODE_CALL_BESIDE_A_CLIENT_CALL[2],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_as_responses_output", [False, True], ids=["stored_as_chat", "stored_as_responses"])
@pytest.mark.parametrize(
    "written",
    [
        pytest.param(_CODE_CALL_BESIDE_A_CLIENT_CALL, id="code-call-first"),
        pytest.param(_CODE_CALL_AFTER_A_CLIENT_CALL, id="client-call-first"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_a_previous_response_id_turn_runs_an_unrun_code_call_where_claude_wrote_it_in_its_container(
    stream: bool,
    written: tuple[dict[str, object], ...],
    stored_as_responses_output: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(written)
    transport: Final = _scripted_transport(server, stream)
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_like_the_proxy(
                await logged_turns.turn(0),
                {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)},
                first if stored_as_responses_output else None,
            ),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[_INVENTORY_COUNT], previous_response_id=first.id, **_CODE_EXECUTION_REQUEST, **transport
            )
        )

    resent: Final = server.request_bodies[1]
    assert resent["messages"][1] == {"role": "assistant", "content": list(written)}
    assert resent.get("container") == (None if stored_as_responses_output else "container_calc")


async def _streamed_code_items(response: object) -> tuple[ResponsesAPIResponse, tuple[Mapping[str, object], ...]]:
    if isinstance(response, ResponsesAPIResponse):
        return response, ()
    events: Final = [event async for event in cast(AsyncIterator[ResponsesAPIStreamingResponse], response)]
    completed: Final = next(event.response for event in events if event.type == "response.completed")
    streamed: Final = tuple(
        cast(Mapping[str, object], event.item.model_dump())
        for event in events
        if event.type == "response.output_item.done" and getattr(event.item, "type", None) == "code_interpreter_call"
    )
    return completed, streamed


_CODE_RESULT_FOR_THE_CALL_BESIDE_THE_CLIENT_CALL: Final = (
    _claude_bash_result("note", "SKU-63\n"),
    {"type": "text", "text": "42 in stock of SKU-63."},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("continuation", ["resend", "previous_response_id"])
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_a_code_result_that_comes_a_reply_after_its_call_shows_the_code_that_ran(
    stream: bool, continuation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude runs a code call written beside a client tool call once the client answers, in the next reply."""
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(
        _CODE_CALL_BESIDE_A_CLIENT_CALL, _CODE_RESULT_FOR_THE_CALL_BESIDE_THE_CLIENT_CALL
    )
    transport: Final = _scripted_transport(server, stream)
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_like_the_proxy(
                await logged_turns.turn(0), {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)}, first
            ),
        )
    )
    follow_up: Final = (
        {"input": [_INVENTORY_COUNT], "previous_response_id": first.id}
        if continuation == "previous_response_id"
        else {
            "input": [
                *_COMPUTE_THEN_LOOK_UP,
                *(item.model_dump(exclude_none=True) for item in first.output),
                _INVENTORY_COUNT,
            ]
        }
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        second, streamed = await _streamed_code_items(
            await litellm.aresponses(**follow_up, **_CODE_EXECUTION_REQUEST, **transport)
        )

    ran: Final = "echo SKU-63 > /tmp/qa_sku.txt && cat /tmp/qa_sku.txt"
    assert [
        (getattr(item, "id", None), getattr(item, "code", None))
        for item in second.output
        if getattr(item, "type", None) == "code_interpreter_call"
    ] == [("srvtoolu_note", ran)]
    assert [(item["id"], item["code"]) for item in streamed] == ([("srvtoolu_note", ran)] if stream else [])


def test_a_sync_resend_of_a_code_call_beside_a_client_call_shows_the_code_its_late_result_ran() -> None:
    server: Final = _ScriptedClaudeConversation(
        _CODE_CALL_BESIDE_A_CLIENT_CALL, _CODE_RESULT_FOR_THE_CALL_BESIDE_THE_CLIENT_CALL
    )
    transport: Final = {
        "api_key": "anthropic-test-key",
        "client": HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(server))),
    }
    first: Final = cast(
        ResponsesAPIResponse,
        litellm.responses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport),
    )

    second: Final = cast(
        ResponsesAPIResponse,
        litellm.responses(
            input=[
                *_COMPUTE_THEN_LOOK_UP,
                *(item.model_dump(exclude_none=True) for item in first.output),
                _INVENTORY_COUNT,
            ],
            **_CODE_EXECUTION_REQUEST,
            **transport,
        ),
    )

    assert [
        getattr(item, "code", None) for item in second.output if getattr(item, "type", None) == "code_interpreter_call"
    ] == ["echo SKU-63 > /tmp/qa_sku.txt && cat /tmp/qa_sku.txt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_as_responses_output", [False, True], ids=["stored_as_chat", "stored_as_responses"])
async def test_a_previous_response_id_turn_offering_no_code_tool_sends_no_code_steps(
    stored_as_responses_output: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged_turns: Final = _LoggedTurns()
    monkeypatch.setattr(litellm, "callbacks", [logged_turns])
    server: Final = _ScriptedClaudeConversation(_CODE_RUN_BEFORE_THINKING)
    transport: Final = _scripted_transport(server, False)
    first: Final = await _completed(
        await litellm.aresponses(input=list(_COMPUTE_THEN_LOOK_UP), **_CODE_EXECUTION_REQUEST, **transport)
    )
    stored: Final = _StoredSpendLogs(
        (
            _turn_stored_like_the_proxy(
                await logged_turns.turn(0),
                {**_CODE_EXECUTION_REQUEST, "input": list(_COMPUTE_THEN_LOOK_UP)},
                first if stored_as_responses_output else None,
            ),
        )
    )

    with patch("litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=stored)):
        await _completed(
            await litellm.aresponses(
                input=[_INVENTORY_COUNT],
                previous_response_id=first.id,
                **{**_CODE_EXECUTION_REQUEST, "tools": [_CODE_EXECUTION_REQUEST["tools"][1]]},
                **transport,
            )
        )

    sent_blocks: Final = [
        block.get("type")
        for block in chain.from_iterable(
            message["content"] if isinstance(message["content"], list) else ()
            for message in server.request_bodies[1]["messages"]
        )
    ]
    assert "server_tool_use" not in sent_blocks
    assert "bash_code_execution_tool_result" not in sent_blocks


def test_a_stored_claude_reply_that_ran_code_beside_a_remote_mcp_tool_goes_back_as_claude_wrote_it() -> None:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    written: Final = (
        _claude_thinking("sig-plan"),
        _claude_bash("calc", "echo $((37 * 91 + 12))"),
        _claude_bash_result("calc", "3379\n"),
        _claude_thinking("sig-check"),
        _CLAUDE_INVENTORY_LOOKUP,
    )
    reply: Final = (
        litellm.AnthropicConfig()
        .transform_parsed_response(
            completion_response={
                "id": "msg_stored",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": list(written),
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 40, "output_tokens": 30},
            },
            raw_response=httpx.Response(200, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")),
            model_response=litellm.ModelResponse(),
            json_mode=False,
        )
        .model_dump()
    )
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={"response": reply},
        proxy_server_request_dict={
            "input": list(_COMPUTE_THEN_LOOK_UP),
            "tools": [*_CODE_EXECUTION_REQUEST["tools"], _REMOTE_MCP_TOOL],
        },
        chat_completion_message_history=[],
        replay_code_execution=True,
    )

    sent: Final = AnthropicConfig().transform_request(
        model="claude-opus-5-6",
        messages=json.loads(
            json.dumps(
                [
                    *(message.model_dump() if isinstance(message, Message) else message for message in history),
                    {"role": "tool", "tool_call_id": "toolu_inventory", "content": "42 units"},
                ]
            )
        ),
        optional_params={"tools": [{"type": "code_execution_20250825", "name": "code_execution"}]},
        litellm_params={},
        headers={},
    )

    assert sent["messages"][1] == {"role": "assistant", "content": list(written)}


def _stored_function_call_after_two_thinking_blocks(stored_as: str, blocks: list[dict[str, str]]) -> dict[str, object]:
    return {
        "responses_output": {
            "object": "response",
            "id": "resp_stored",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
            ],
        },
        "chat_reply": {
            "id": "chatcmpl-stored",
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
                                "function": {"name": "record_result", "arguments": "{}"},
                            }
                        ],
                        "thinking_blocks": blocks,
                        "provider_specific_fields": {"thinking_blocks": blocks},
                    },
                }
            ],
        },
    }[stored_as]


@pytest.mark.parametrize("stored_as", ["responses_output", "chat_reply"])
@pytest.mark.parametrize(
    ("model", "kept_blocks"),
    [
        pytest.param("claude-sonnet-5-6", 2, id="model_that_binds_thinking_blocks"),
        pytest.param("claude-sonnet-4-6", 1, id="model_that_does_not"),
    ],
)
def test_a_stored_turn_that_offered_remote_mcp_replays_every_block_of_a_model_that_binds_thinking_blocks(
    stored_as: str, model: str, kept_blocks: int
) -> None:
    blocks: Final = [
        {"type": "thinking", "thinking": "Count them first.", "signature": "sig-first"},
        {"type": "thinking", "thinking": "Now check the count.", "signature": "sig-second"},
    ]
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={
            "model": model,
            "custom_llm_provider": "anthropic",
            "response": _stored_function_call_after_two_thinking_blocks(stored_as, blocks),
        },
        proxy_server_request_dict={
            "input": [{"role": "user", "content": "Count the solutions, then record the result."}],
            "tools": [
                _REMOTE_MCP_TOOL,
                {"type": "function", "name": "record_result", "parameters": {"type": "object"}},
            ],
        },
        chat_completion_message_history=[],
    )

    assistants: Final = [message for message in history if message["role"] == "assistant"]
    assert [message["thinking_blocks"] for message in assistants] == [blocks[-kept_blocks:]]


def test_a_stored_turn_whose_input_resent_an_older_models_remote_mcp_turn_replays_its_newest_thinking_block() -> None:
    signature: Final = base64.b64encode(b"\x0a\x15\x32\x11claude-sonnet-4-6\x38\x00").decode()
    blocks: Final = [
        {"type": "thinking", "thinking": "Look first.", "signature": signature},
        {"type": "thinking", "thinking": "Now pick one.", "signature": signature},
    ]
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={"model": "claude-sonnet-5-6", "custom_llm_provider": "anthropic", "response": {}},
        proxy_server_request_dict={
            "input": [
                {"role": "user", "content": "Read the wiki, then record the result."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(blocks)},
                {"type": "function_call", "call_id": "call_1", "name": "record_result", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "recorded"},
            ],
            "tools": [
                _REMOTE_MCP_TOOL,
                {"type": "function", "name": "record_result", "parameters": {"type": "object"}},
            ],
        },
        chat_completion_message_history=[],
    )

    assistants: Final = [message for message in history if message["role"] == "assistant"]
    assert [message["thinking_blocks"] for message in assistants] == [blocks[-1:]]


@pytest.mark.parametrize(
    ("model", "provider", "replayed_blocks"),
    [
        pytest.param("claude-sonnet-5-6", "anthropic", [], id="model_that_binds_thinking_blocks"),
        pytest.param("claude-sonnet-4-6", "anthropic", [["sig-search"], ["sig-first"]], id="model_that_does_not"),
        pytest.param(
            "anthropic.claude-sonnet-5-6",
            "bedrock",
            [["sig-search"], ["sig-first"]],
            id="route_that_never_runs_the_remote_mcp_step",
        ),
    ],
)
def test_a_stored_turn_that_offered_remote_mcp_replays_no_thinking_once_the_spend_log_cut_a_reasoning_item(
    model: str, provider: str, replayed_blocks: list[list[str]]
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import _sanitize_request_body_for_spend_logs_payload

    search_blocks: Final = [{"type": "thinking", "thinking": "Search first.", "signature": "sig-search"}]
    answer_blocks: Final = [
        {"type": "thinking", "thinking": "Ask the wiki.", "signature": "sig-first"},
        {"type": "thinking", "thinking": "Compare. " * 300, "signature": "sig-newest-" + "s" * 1500},
    ]
    stored_request: Final = _sanitize_request_body_for_spend_logs_payload(
        {
            "input": [
                {"role": "user", "content": "Search, then read the wiki and compare."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": json.dumps(search_blocks)},
                {"type": "web_search_call", "id": "srvtoolu_1", "status": "completed", "action": {"type": "search", "query": "litellm"}},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Found it."}]},
                {"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": json.dumps(answer_blocks)},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Compared."}]},
                {"role": "user", "content": "What is 17 times 23?"},
            ],
            "tools": [_REMOTE_MCP_TOOL],
        }
    )

    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        spend_log={"model": model, "custom_llm_provider": provider, "response": {}},
        proxy_server_request_dict=stored_request,
        chat_completion_message_history=[],
    )

    assert [
        [block["signature"] for block in message["thinking_blocks"]]
        for message in history
        if message["role"] == "assistant" and message.get("thinking_blocks")
    ] == replayed_blocks


def test_a_stored_turn_keeps_its_hosted_search_result_once_the_spend_log_cut_another_reasoning_item() -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import _sanitize_request_body_for_spend_logs_payload
    from litellm.responses.litellm_completion_transformation.reasoning_items import (
        decode_late_hosted_tool_results,
        decode_thinking_blocks,
    )
    from litellm.responses.litellm_completion_transformation.session_handler import (
        _without_thinking_when_an_item_was_cut,
    )

    search_result: Final = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
    stored_request: Final = _sanitize_request_body_for_spend_logs_payload(
        {
            "input": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": json.dumps(
                        [{"type": "thinking", "thinking": "Search first.", "signature": "sig-search"}, search_result]
                    ),
                },
                {
                    "type": "reasoning",
                    "id": "rs_2",
                    "summary": [],
                    "encrypted_content": json.dumps(
                        [{"type": "thinking", "thinking": "Compare. " * 300, "signature": "s" * 1500}]
                    ),
                },
            ]
        }
    )

    kept: Final = [
        item.get("encrypted_content") for item in _without_thinking_when_an_item_was_cut(stored_request["input"])
    ]

    assert [(decode_thinking_blocks(content), list(decode_late_hosted_tool_results(content))) for content in kept] == [
        (None, [search_result]),
        (None, []),
    ]
