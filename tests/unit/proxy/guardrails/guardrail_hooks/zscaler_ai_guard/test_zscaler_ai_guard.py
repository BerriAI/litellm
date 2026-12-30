"""
Unit tests for Zscaler AI Guard guardrail

Tests covering:
- API call handling (ALLOW, BLOCK, errors)
- Policy ID precedence (metadata > user_api_key > team > init)
- Boolean config parameter handling (send_user_api_key_*)
- Metadata resolution (pre-call vs post-call)
- Header preparation with kwargs
- resolve-and-execute-policy endpoint (policyId omission)
"""

import asyncio
import importlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import respx
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException
from mcp.types import CallToolResult, TextContent

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_endpoints import get_provider_specific_params
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
from litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard import ZscalerAIGuard, initialize_guardrail
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.proxy.mcp_server.guardrail_translation.handler import MCPGuardrailTranslationHandler
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.utils import Delta, GenericGuardrailAPIInputs, ModelResponseStream, StreamingChoices
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


def test_supports_llm_and_mcp_event_hooks() -> None:
    assert ZscalerAIGuard.get_supported_event_hooks() == [
        GuardrailEventHooks.pre_call,
        GuardrailEventHooks.post_call,
        GuardrailEventHooks.pre_mcp_call,
        GuardrailEventHooks.during_mcp_call,
        GuardrailEventHooks.post_mcp_call,
    ]


@pytest.mark.asyncio
async def test_make_zscaler_ai_guard_api_call_allow():
    """Test Zscaler AI Guard API call when response action is 'ALLOW'."""
    # Mock the Zscaler AI Guard API response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "statusCode": 200,
        "action": "ALLOW",
        "zscaler_ai_guard_response": {},
    }

    guardrail = ZscalerAIGuard(api_key="test_api_key", api_base="http://example.com", policy_id=1)
    with patch.object(guardrail, "_send_request", new_callable=AsyncMock) as mock_send_request:
        mock_send_request.return_value = mock_response
        result = await guardrail.make_zscaler_ai_guard_api_call(
            guardrail.zscaler_ai_guard_url,
            guardrail.api_key,
            guardrail.policy_id,
            "IN",
            "Test content",
        )

        assert result["action"] == "ALLOW"
        assert result["zscaler_ai_guard_response"]["zscaler_ai_guard_response"] == {}  # Validating response structure
        assert result["direction"] == "IN"  # Check additional fields returned


@pytest.mark.asyncio
async def test_make_zscaler_ai_guard_api_call_block():
    """Test Zscaler AI Guard API call when response action is 'BLOCK'."""
    # Mock the Zscaler AI Guard API response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "statusCode": 200,
        "action": "BLOCK",
        "transactionId": "12345",
        "detectorResponses": {"detector-1": {"triggered": True, "action": "BLOCK"}},
    }

    guardrail = ZscalerAIGuard(api_key="test_api_key", api_base="http://example.com", policy_id=1)
    with patch.object(guardrail, "_send_request", new_callable=AsyncMock) as mock_send_request:
        mock_send_request.return_value = mock_response
        result = await guardrail.make_zscaler_ai_guard_api_call(
            guardrail.zscaler_ai_guard_url,
            guardrail.api_key,
            guardrail.policy_id,
            "IN",
            "Blocked content",
        )

        assert result["action"] == "BLOCK"
        assert result["zscaler_ai_guard_response"]["transactionId"] == "12345"
        assert result["zscaler_ai_guard_response"]["detectorResponses"]["detector-1"]["action"] == "BLOCK"


@pytest.mark.asyncio
async def test_make_zscaler_ai_guard_api_call_request_exception():
    """Test Zscaler AI Guard API call where an exception in the request occurs."""
    guardrail = ZscalerAIGuard(api_key="test_api_key", api_base="http://example.com", policy_id=1)
    with patch.object(guardrail, "_send_request", new_callable=AsyncMock) as mock_send_request:
        mock_send_request.side_effect = Exception("Connection error")

        with pytest.raises(HTTPException) as e:
            await guardrail.make_zscaler_ai_guard_api_call(
                guardrail.zscaler_ai_guard_url,
                guardrail.api_key,
                guardrail.policy_id,
                "IN",
                "Error content",
            )

        assert e.value.status_code == 500
        assert "Connection error" in e.value.detail["reason"]


def test_extract_blocking_info():
    """Test extract_blocking_info method."""
    guardrail = ZscalerAIGuard(api_key="test_api_key", api_base="http://example.com", policy_id=1)

    response = {
        "transactionId": "12345",
        "detectorResponses": {
            "detector1": {"triggered": True, "action": "BLOCK"},
            "detector2": {"triggered": False, "action": "ALLOW"},
        },
    }

    blocking_info = guardrail.extract_blocking_info(response)

    assert blocking_info["transactionId"] == "12345"
    assert blocking_info["blockingDetectors"] == ["detector1"]


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_apply_guardrail_text_concatenation(mock_api_call):
    """
    Test that `apply_guardrail` correctly concatenates texts.
    """
    guardrail = ZscalerAIGuard(policy_id=100)
    inputs = {"texts": ["Hello", "world"]}
    request_data = {}

    await guardrail.apply_guardrail(inputs, request_data, "request")

    mock_api_call.assert_called_once()
    call_args = mock_api_call.call_args
    assert call_args.kwargs["content"] == "Hello world"


_CONVERSATION: Final = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is two plus two?"},
    {"role": "assistant", "content": "Four."},
]


async def _execute_policy_bodies(
    inputs: GenericGuardrailAPIInputs,
    input_type: Literal["request", "response"],
    scan_only_tool_results: bool = False,
) -> tuple[object, ...]:
    received: Final = asyncio.Queue[object]()

    async def execute_policy(request: web.Request) -> web.Response:
        await received.put(await request.json())
        return web.json_response({"statusCode": 200, "action": "ALLOW"})

    app: Final = web.Application()
    app.router.add_post("/v1/detection/execute-policy", execute_policy)
    handler: Final = InMemoryGuardrailHandler()
    async with TestServer(app) as server:
        guardrail_id: Final = handler.initialize_guardrail(
            guardrail={
                "guardrail_name": "zscaler-last-user-turn",
                "litellm_params": {
                    "guardrail": "zscaler_ai_guard",
                    "mode": "pre_call",
                    "api_key": "test_key",
                    "api_base": str(server.make_url("/v1/detection/execute-policy")),
                    "policy_id": 1,
                    "scan_only_tool_results": scan_only_tool_results,
                },
            },
        )["guardrail_id"]
        try:
            guardrail: Final = handler.guardrail_id_to_custom_guardrail[guardrail_id]
            assert guardrail is not None
            returned: Final = await guardrail.apply_guardrail(inputs, {}, input_type)
        finally:
            handler.delete_in_memory_guardrail(guardrail_id)

    assert returned is inputs
    return tuple(received.get_nowait() for _ in range(received.qsize()))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inputs", "expected_content"),
    [
        (
            {
                "texts": ["every", "message", "flattened"],
                "structured_messages": [*_CONVERSATION, {"role": "user", "content": "And three plus three?"}],
            },
            "And three plus three?",
        ),
        (
            {
                "texts": ["every", "message", "flattened"],
                "structured_messages": [
                    *_CONVERSATION,
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "And three"}, {"type": "text", "text": "plus three?"}],
                    },
                ],
            },
            "And three plus three?",
        ),
        (
            {
                "texts": ["every", "message", "flattened"],
                "structured_messages": [
                    *_CONVERSATION,
                    {"role": "user", "content": "And three plus three?"},
                    {"role": "user", "content": "Answer in words."},
                ],
            },
            "And three plus three? Answer in words.",
        ),
        (
            {
                "texts": ["Summarize", "this report"],
                "structured_messages": [
                    {
                        "role": "user",
                        "parts": [{"kind": "text", "text": "Summarize"}, {"kind": "text", "text": "this report"}],
                        "messageId": "msg-1",
                    }
                ],
            },
            "Summarize this report",
        ),
        ({"texts": ["first input", "second input"]}, "first input second input"),
        (
            {
                "texts": ["every", "message"],
                "structured_messages": [*_CONVERSATION, {"role": "assistant", "content": "Prefilled answer:"}],
            },
            "What is two plus two?",
        ),
        (
            {
                "texts": ["every", "message"],
                "structured_messages": [
                    *_CONVERSATION,
                    {"role": "tool", "tool_call_id": "call_1", "content": "tool output"},
                ],
            },
            "What is two plus two?",
        ),
        (
            {
                "texts": ["every", "message"],
                "structured_messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "assistant", "content": "Prefilled answer:"},
                ],
            },
            None,
        ),
        (
            {
                "texts": ["You are a helpful assistant.", "   "],
                "structured_messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "   "},
                ],
            },
            None,
        ),
        (
            {
                "texts": ["every", "message", "\n"],
                "structured_messages": [
                    *_CONVERSATION,
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "\n"},
                            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                        ],
                    },
                ],
            },
            None,
        ),
    ],
    ids=[
        "string-content",
        "content-parts",
        "consecutive-user-messages",
        "a2a-message-parts",
        "texts-only-route",
        "ends-on-assistant",
        "ends-on-tool",
        "no-user-message",
        "whitespace-only-latest-turn",
        "whitespace-text-beside-image",
    ],
)
async def test_request_scan_sends_only_the_last_user_turn(
    inputs: GenericGuardrailAPIInputs, expected_content: str | None
) -> None:
    bodies: Final = await _execute_policy_bodies(inputs, "request")

    assert bodies == (
        () if expected_content is None else ({"direction": "IN", "content": expected_content, "policyId": 1},)
    )


@pytest.mark.asyncio
async def test_response_scan_sends_every_text() -> None:
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["First choice.", "Second choice."],
        structured_messages=[*_CONVERSATION, {"role": "user", "content": "And three plus three?"}],
    )

    bodies: Final = await _execute_policy_bodies(inputs, "response")

    assert bodies == ({"direction": "OUT", "content": "First choice. Second choice.", "policyId": 1},)


@pytest.mark.asyncio
async def test_scan_only_tool_results_sends_the_tool_results() -> None:
    inputs: Final = GenericGuardrailAPIInputs(
        texts=["Sunny, 22C"],
        structured_messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            {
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
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22C"},
        ],
    )

    bodies: Final = await _execute_policy_bodies(inputs, "request", scan_only_tool_results=True)

    assert bodies == ({"direction": "IN", "content": "Sunny, 22C", "policyId": 1},)


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_policy_id_from_request_metadata(mock_api_call):
    """
    Test policy_id is picked from request metadata (highest precedence).
    """
    guardrail = ZscalerAIGuard(policy_id=100)
    inputs = {"texts": ["test"]}
    request_data = {
        "metadata": {
            "zguard_policy_id": 1,
            "user_api_key_metadata": {"zguard_policy_id": 2},
            "team_metadata": {"zguard_policy_id": 3},
        }
    }

    await guardrail.apply_guardrail(inputs, request_data, "request")

    mock_api_call.assert_called_once()
    assert mock_api_call.call_args.kwargs["policy_id"] == 1


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_policy_id_from_user_api_key_metadata(mock_api_call):
    """
    Test policy_id is picked from user_api_key_metadata (2nd precedence).
    """
    guardrail = ZscalerAIGuard(policy_id=100)
    inputs = {"texts": ["test"]}
    request_data = {
        "metadata": {
            "user_api_key_metadata": {"zguard_policy_id": 2},
            "team_metadata": {"zguard_policy_id": 3},
        }
    }

    await guardrail.apply_guardrail(inputs, request_data, "request")

    mock_api_call.assert_called_once()
    assert mock_api_call.call_args.kwargs["policy_id"] == 2


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_policy_id_from_team_metadata(mock_api_call):
    """
    Test policy_id is picked from team_metadata (3rd precedence).
    """
    guardrail = ZscalerAIGuard(policy_id=100)
    inputs = {"texts": ["test"]}
    request_data = {"metadata": {"team_metadata": {"zguard_policy_id": 3}}}

    await guardrail.apply_guardrail(inputs, request_data, "request")

    mock_api_call.assert_called_once()
    assert mock_api_call.call_args.kwargs["policy_id"] == 3


@pytest.mark.asyncio
async def test_policy_id_from_existing_mcp_team_metadata(respx_mock: respx.MockRouter, httpx_transport: None) -> None:
    url: Final = "https://zscaler.example/v1/detection/execute-policy"
    endpoint: Final = respx_mock.post(url).respond(json={"statusCode": 200, "action": "ALLOW"})
    guardrail: Final = ZscalerAIGuard(api_key="test_key", api_base=url, policy_id=1)
    data: Final = {
        "mcp_tool_name": "lookup",
        "metadata": {"user_api_key_team_metadata": {"zguard_policy_id": 3}},
    }

    await guardrail.apply_guardrail({"texts": ["Paris"]}, data, "request")

    assert endpoint.call_count == 1
    assert json.loads(endpoint.calls.last.request.content) == {
        "content": "Paris lookup",
        "direction": "IN",
        "policyId": 3,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_policy", "key_policy", "team_policy", "expected_policy"),
    [(31, 51, 91, 31), (None, 51, 91, 51), (None, None, 91, 91), (None, None, None, 27)],
)
async def test_post_mcp_uses_effective_policy_precedence(
    respx_mock: respx.MockRouter,
    httpx_transport: None,
    request_policy: int | None,
    key_policy: int | None,
    team_policy: int | None,
    expected_policy: int,
) -> None:
    url: Final = "https://zscaler.example/v1/detection/execute-policy"
    endpoint: Final = respx_mock.post(url).respond(json={"statusCode": 200, "action": "ALLOW"})
    guardrail: Final = ZscalerAIGuard(api_key="test_key", api_base=url, policy_id=27)
    auth: Final = UserAPIKeyAuth(
        metadata={"zguard_policy_id": key_policy} if key_policy is not None else {},
        team_metadata={"zguard_policy_id": team_policy} if team_policy is not None else {},
    )
    response: Final = CallToolResult(content=[TextContent(type="text", text="Paris")])

    returned: Final = await MCPGuardrailTranslationHandler().process_output_response(
        response=response,
        guardrail_to_apply=guardrail,
        user_api_key_dict=auth,
        request_data={"metadata": {"zguard_policy_id": request_policy} if request_policy is not None else {}},
    )

    assert returned is response
    assert endpoint.call_count == 1
    assert json.loads(endpoint.calls.last.request.content) == {
        "content": "Paris",
        "direction": "OUT",
        "policyId": expected_policy,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("description", ("", "Accept an integer"))
async def test_scans_numeric_only_mcp_arguments(
    respx_mock: respx.MockRouter, httpx_transport: None, description: str
) -> None:
    url: Final = "https://zscaler.example/v1/detection/execute-policy"
    endpoint: Final = respx_mock.post(url).respond(json={"statusCode": 200, "action": "ALLOW"})
    guardrail: Final = ZscalerAIGuard(api_key="test_key", api_base=url, policy_id=1)
    data: Final = {"mcp_tool_name": "accept_number", "mcp_arguments": {"card_number": 4111111111111111}}
    texts: Final = [description] if description else []

    await guardrail.apply_guardrail({"texts": texts}, data, "request")

    assert endpoint.call_count == 1
    assert json.loads(endpoint.calls.last.request.content) == {
        "content": " ".join((*texts, "accept_number", "card_number", "4111111111111111")),
        "direction": "IN",
        "policyId": 1,
    }


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_policy_id_from_init(mock_api_call):
    """
    Test policy_id is picked from guardrail initialization (lowest precedence).
    """
    guardrail = ZscalerAIGuard(policy_id=100)
    inputs = {"texts": ["test"]}
    request_data = {"metadata": {}}

    await guardrail.apply_guardrail(inputs, request_data, "request")

    mock_api_call.assert_called_once()
    assert mock_api_call.call_args.kwargs["policy_id"] == 100


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_policy_id_zero_from_request_metadata(mock_api_call):
    """
    Test policy_id=0 is correctly picked. Make sure pick exact policy_id which users set
    """
    guardrail = ZscalerAIGuard(policy_id=100)
    inputs = {"texts": ["test"]}
    request_data = {
        "metadata": {
            "zguard_policy_id": 0,
        }
    }
    await guardrail.apply_guardrail(inputs, request_data, "request")
    mock_api_call.assert_called_once()
    assert mock_api_call.call_args.kwargs["policy_id"] == 0


@pytest.mark.asyncio
async def test_should_use_config_send_user_api_key_alias_when_true():
    """Test that send_user_api_key_alias=True from config is used (not overridden by env)"""
    guardrail = ZscalerAIGuard(
        api_key="test_key",
        send_user_api_key_alias=True,
    )
    assert guardrail.send_user_api_key_alias is True


@pytest.mark.asyncio
async def test_should_preserve_policy_id_zero_in_init():
    """Test that policy_id=0 is preserved (not treated as falsy and overridden by env)"""
    guardrail = ZscalerAIGuard(
        api_key="test_key",
        policy_id=0,
    )
    assert guardrail.policy_id == 0


@pytest.mark.asyncio
async def test_should_resolve_from_litellm_metadata_during_post_call():
    """Test that user_api_key_alias is resolved from litellm_metadata during post-call"""
    request_data = {"litellm_metadata": {"user_api_key_alias": "test-alias-post-call"}}
    result = ZscalerAIGuard._resolve_metadata_value(request_data, "user_api_key_alias")
    assert result == "test-alias-post-call"


@pytest.mark.asyncio
async def test_should_resolve_user_api_key_key_alias_mapping():
    """Test key_alias -> user_api_key_key_alias mapping in litellm_metadata"""
    request_data = {"litellm_metadata": {"user_api_key_key_alias": "test-key-alias"}}
    result = ZscalerAIGuard._resolve_metadata_value(request_data, "user_api_key_alias")
    assert result == "test-key-alias"


@pytest.mark.asyncio
async def test_should_include_user_api_key_alias_header():
    """Test that user-api-key-alias header is included when send_user_api_key_alias is True"""
    guardrail = ZscalerAIGuard(
        api_key="test_key",
        send_user_api_key_alias=True,
    )
    headers = guardrail._prepare_headers("test_key", user_api_key_alias="test-alias")
    assert headers.get("user-api-key-alias") == "test-alias"


@pytest.mark.asyncio
async def test_should_omit_policy_id_when_zero_or_negative():
    """Test that policyId is omitted from request body when policy_id <= 0 (for resolve-and-execute-policy)"""
    guardrail = ZscalerAIGuard(
        api_key="test_key",
        policy_id=-1,
    )

    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "statusCode": 200,
        "action": "ALLOW",
    }

    with patch.object(guardrail, "_send_request", new_callable=AsyncMock) as mock_send:
        mock_send.return_value = mock_response

        await guardrail.make_zscaler_ai_guard_api_call(
            zscaler_ai_guard_url="http://example.com",
            api_key="test_key",
            policy_id=-1,
            direction="OUT",
            content="test content",
        )

        call_args = mock_send.call_args
        data = call_args[0][2]  # Third positional arg is data
        assert "policyId" not in data


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_apply_guardrail_block_raises_400(mock_api_call):
    """
    When the guardrail returns BLOCK, apply_guardrail must raise HTTPException
    with status_code=400 (not 500).
    """
    mock_api_call.return_value = {
        "action": "BLOCK",
        "zscaler_ai_guard_response": {
            "transactionId": "tx-123",
            "detectorResponses": {"detector1": {"action": "BLOCK"}},
        },
    }
    guardrail = ZscalerAIGuard(api_key="test_key", policy_id=1)
    inputs = {"texts": ["inject malicious content"]}
    request_data = {}

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(inputs, request_data, "request")

    assert exc_info.value.status_code == 400
    assert "blocked" in exc_info.value.detail["error"].lower()


@pytest.mark.asyncio
@patch(
    "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.ZscalerAIGuard.make_zscaler_ai_guard_api_call",
    new_callable=AsyncMock,
)
async def test_apply_guardrail_block_does_not_log_error(mock_api_call):
    """
    Regression: a BLOCK is intentional guardrail behavior, not a failure.
    apply_guardrail must NOT call verbose_proxy_logger.error when content is blocked.
    """
    mock_api_call.return_value = {
        "action": "BLOCK",
        "zscaler_ai_guard_response": {
            "transactionId": "tx-456",
            "detectorResponses": {"detector1": {"action": "BLOCK"}},
        },
    }
    guardrail = ZscalerAIGuard(api_key="test_key", policy_id=1)
    inputs = {"texts": ["blocked content"]}
    request_data = {}

    with patch(
        "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.zscaler_ai_guard.verbose_proxy_logger"
    ) as mock_logger:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(inputs, request_data, "request")

        mock_logger.error.assert_not_called()

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_send_request_uses_default_timeout_when_unconfigured():
    """
    Regression: unconfigured guardrails must keep the historical 5s timeout.
    """
    guardrail = ZscalerAIGuard(api_key="test_key", policy_id=1)

    assert guardrail.timeout == 5.0

    with patch(
        "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.zscaler_ai_guard.get_async_httpx_client"
    ) as mock_get_client:
        mock_client = Mock()
        mock_client.post = AsyncMock(return_value=Mock(status_code=200))
        mock_get_client.return_value = mock_client

        await guardrail._send_request("http://example.com", {}, {})

    assert mock_client.post.call_args.kwargs["timeout"] == 5.0


@pytest.mark.asyncio
async def test_send_request_uses_configured_timeout():
    """
    Regression for LIT-5222: a configured timeout must reach the HTTP call.

    Before the fix _send_request passed a module-level constant, so a slow
    upstream failed at 5s with `Timeout passed=5` no matter what was configured.
    """
    guardrail = ZscalerAIGuard(api_key="test_key", policy_id=1, timeout=30)

    assert guardrail.timeout == 30

    with patch(
        "litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard.zscaler_ai_guard.get_async_httpx_client"
    ) as mock_get_client:
        mock_client = Mock()
        mock_client.post = AsyncMock(return_value=Mock(status_code=200))
        mock_get_client.return_value = mock_client

        await guardrail._send_request("http://example.com", {}, {})

    assert mock_client.post.call_args.kwargs["timeout"] == 30


def test_initialize_guardrail_forwards_configured_timeout():
    """
    Regression for LIT-5222: the `timeout` key from config.yaml must survive
    initialization. It reaches LitellmParams already, but the initializer used
    to drop it before it could reach the guardrail instance.
    """
    from litellm.proxy.guardrails.guardrail_hooks.zscaler_ai_guard import (
        initialize_guardrail,
    )
    from litellm.types.guardrails import LitellmParams

    litellm_params = LitellmParams(
        guardrail="zscaler_ai_guard",
        mode="pre_call",
        api_key="test_key",
        api_base="http://example.com",
        policy_id=1,
        timeout="30",
    )

    guardrail = initialize_guardrail(litellm_params, {"guardrail_name": "zscaler-configured-timeout"})

    assert guardrail.timeout == 30.0


def test_config_model_exposes_timeout_to_dashboard():
    """
    The dashboard guardrail form is built from get_config_model(), so the field
    has to be declared there for the setting to be reachable outside config.yaml.
    """
    config_model = ZscalerAIGuard.get_config_model()

    assert config_model is not None
    assert "timeout" in config_model.model_fields


@pytest.mark.parametrize("bad_timeout", [0, -1])
def test_non_positive_timeout_falls_back_to_default(bad_timeout):
    """
    Regression: httpx rejects a negative timeout and treats 0 as "fail
    immediately", so a non-positive value would break every scan instead of
    relaxing the limit the operator was trying to raise.
    """
    guardrail = ZscalerAIGuard(api_key="test_key", policy_id=1, timeout=bad_timeout)

    assert guardrail.timeout == 5.0


def test_update_in_memory_litellm_params_keeps_timeout_resolved():
    """
    Regression: the base implementation copies every LitellmParams attribute
    onto the guardrail, so an unset timeout would overwrite the resolved value
    with None and silently fall back to the shared client's 600s default.
    """
    from litellm.types.guardrails import LitellmParams

    guardrail = ZscalerAIGuard(api_key="test_key", policy_id=1, timeout=30)
    assert guardrail.timeout == 30

    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="zscaler_ai_guard", mode="pre_call", api_key="test_key")
    )
    assert guardrail.timeout == 5.0

    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="zscaler_ai_guard", mode="pre_call", api_key="test_key", timeout=45)
    )
    assert guardrail.timeout == 45.0


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function", autouse=True)
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Saves and restores litellm callback/global state so tests don't leak
    side effects. Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("set_verbose", "cache", "num_retries"):
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in ("success_callback", "failure_callback", "_async_success_callback", "_async_failure_callback"):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    yield
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)


@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type", ["request", "response"])
@pytest.mark.parametrize(
    ("request_data", "expected_body_user"),
    [
        ({"user": "alice@example.com"}, "alice@example.com"),
        ({}, None),
        ({"user": None}, None),
        ({"user": ""}, None),
        ({"user": 12345}, None),
        ({"user": ["alice@example.com"]}, None),
    ],
)
async def test_apply_guardrail_sends_request_user_in_execute_policy_body(
    request_data: dict[str, object],
    expected_body_user: str | None,
    input_type: Literal["request", "response"],
) -> None:
    received: Final = asyncio.Queue[object]()

    async def execute_policy(request: web.Request) -> web.Response:
        await received.put(await request.json())
        return web.json_response({"statusCode": 200, "action": "ALLOW"})

    app: Final = web.Application()
    app.router.add_post("/v1/detection/execute-policy", execute_policy)
    async with TestServer(app) as server:
        guardrail: Final = ZscalerAIGuard(
            api_key="test_key",
            api_base=str(server.make_url("/v1/detection/execute-policy")),
            policy_id=1,
        )
        await guardrail.apply_guardrail({"texts": ["hello"]}, request_data, input_type)

    body: Final = received.get_nowait()
    assert received.empty()
    assert body == {
        "direction": "OUT" if input_type == "response" else "IN",
        "content": "hello",
        "policyId": 1,
        **({"user": expected_body_user} if expected_body_user is not None else {}),
    }


_SECRET: Final = "jane@example.com"
_PIECES: Final = ("Hi", f" {_SECRET}", " is", " my", " work", " email", " for", " the", " report", ".")
_EXECUTE_POLICY: Final = "/v1/detection/execute-policy"
_EVENT_LOOP_TURNS: Final = 10_000
_STREAMING_SETTINGS: Final = frozenset(
    {
        "streaming_sampling_rate",
        "streaming_end_of_stream_only",
        "streaming_buffer_until_moderated",
        "streaming_buffer_release_on_scan",
        "streaming_scan_in_background",
    }
)


@dataclass(frozen=True, slots=True)
class _Streamed:
    text: str
    error_frames: int
    raised: HTTPException | None
    scans: tuple[str, ...]


def _chunk(content: str | None, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        model="gpt-4o-mini",
        choices=[StreamingChoices(index=0, delta=Delta(content=content), finish_reason=finish_reason)],
    )


async def _upstream() -> AsyncIterator[ModelResponseStream]:
    for piece in _PIECES:
        yield _chunk(piece)
    yield _chunk(None, "stop")


def _blocks_the_secret(content: str, _earlier: int) -> bool:
    return _SECRET in content


def _blocks_after_the_first_scan(_content: str, earlier: int) -> bool:
    return earlier > 0


async def _stream_through_ai_guard(
    settings: Mapping[str, object],
    blocked: Callable[[str, int], bool],
    before_verdict: Callable[[int], Awaitable[None]] | None = None,
    on_piece: Callable[[int], None] | None = None,
) -> _Streamed:
    """Stream `_PIECES` through a post_call guardrail built from config litellm_params against an in-process AI Guard."""
    scans: Final[list[str]] = []

    async def execute_policy(request: httpx.Request) -> httpx.Response:
        content: Final = json.loads(request.content)["content"]
        verdict: Final = "BLOCK" if blocked(content, len(scans)) else "ALLOW"
        scans.append(content)
        if before_verdict is not None:
            await before_verdict(len(scans))
        return httpx.Response(
            200, json={"statusCode": 200, "action": verdict, "transactionId": "txn-1", "detectorResponses": {}}
        )

    guardrail: Final = initialize_guardrail(
        LitellmParams(
            guardrail="zscaler_ai_guard",
            mode="post_call",
            api_key="test_key",
            api_base=f"http://ai-guard.test{_EXECUTE_POLICY}",
            policy_id=1,
            **settings,
        ),
        {"guardrail_name": "zscaler-streaming"},
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(execute_policy)),
    )
    texts: Final[list[str]] = []
    frames: Final[list[bytes]] = []
    try:
        async for item in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test", request_route="/chat/completions"),
            response=_upstream(),
            request_data={
                "messages": [{"role": "user", "content": "contact?"}],
                "guardrail_to_apply": guardrail,
                "metadata": {"guardrails": ["zscaler-streaming"]},
            },
        ):
            if isinstance(item, bytes):
                frames.append(item)
                continue
            assert isinstance(item, ModelResponseStream), item
            text = item.choices[0].delta.content or ""
            if text:
                texts.append(text)
                if on_piece is not None:
                    on_piece(len(texts))
    except HTTPException as raised:
        return _Streamed("".join(texts), len(frames), raised, tuple(scans))
    return _Streamed("".join(texts), len(frames), None, tuple(scans))


@pytest.mark.asyncio
async def test_unset_streaming_settings_keep_the_sampled_live_stream() -> None:
    streamed: Final = await _stream_through_ai_guard({}, _blocks_the_secret)

    assert streamed.raised is None
    assert streamed.text == "".join(_PIECES[:4])
    assert streamed.error_frames == 1
    assert streamed.scans == ("".join(_PIECES[:5]),)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {"streaming_buffer_until_moderated": True},
        {"streaming_buffer_until_moderated": "true"},
        {"optional_params": {"streaming_buffer_until_moderated": True}},
    ],
    ids=["bool", "string", "nested"],
)
async def test_buffer_until_moderated_from_config_withholds_a_blocked_stream(settings: Mapping[str, object]) -> None:
    streamed: Final = await _stream_through_ai_guard(settings, _blocks_the_secret)

    assert streamed.text == ""
    assert streamed.raised is not None and streamed.raised.status_code == 400
    assert streamed.scans == ("".join(_PIECES),)


@pytest.mark.asyncio
async def test_end_of_stream_only_from_config_scans_the_finished_stream_once() -> None:
    streamed: Final = await _stream_through_ai_guard({"streaming_end_of_stream_only": True}, _blocks_the_secret)

    assert streamed.text == "".join(_PIECES)
    assert streamed.error_frames == 1
    assert streamed.scans == ("".join(_PIECES),)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {"streaming_sampling_rate": 1},
        {"streaming_sampling_rate": "1"},
        {"optional_params": {"streaming_sampling_rate": 1}},
        {"optional_params": {"streaming_sampling_rate": 5}, "streaming_sampling_rate": 1},
        {"optional_params": {"streaming_sampling_rate": 1}, "streaming_sampling_rate": "abc"},
        {"optional_params": {"streaming_sampling_rate": 1}, "streaming_sampling_rate": None},
    ],
    ids=["int", "string", "nested", "flat_wins_over_nested", "invalid_flat_keeps_nested", "null_flat_keeps_nested"],
)
async def test_sampling_rate_from_config_stops_the_stream_before_the_flagged_piece(
    settings: Mapping[str, object],
) -> None:
    streamed: Final = await _stream_through_ai_guard(settings, _blocks_the_secret)

    assert streamed.text == _PIECES[0]
    assert streamed.error_frames == 1
    assert streamed.scans == (_PIECES[0], "".join(_PIECES[:2]))


@pytest.mark.asyncio
async def test_release_on_scan_from_config_releases_only_the_passing_window() -> None:
    streamed: Final = await _stream_through_ai_guard(
        {"streaming_buffer_until_moderated": True, "streaming_buffer_release_on_scan": True},
        _blocks_after_the_first_scan,
    )

    assert streamed.text == "".join(_PIECES[:5])
    assert streamed.error_frames == 1
    assert streamed.scans == ("".join(_PIECES[:5]), "".join(_PIECES))


@pytest.mark.asyncio
async def test_scan_in_background_from_config_streams_while_the_first_scan_is_pending() -> None:
    every_piece_read: Final = asyncio.Event()
    every_piece_read_before_first_verdict: Final[list[bool]] = []

    def note_piece(count: int) -> None:
        if count == len(_PIECES):
            every_piece_read.set()

    async def hold_first_scan(scan: int) -> None:
        if scan > 1:
            return
        for _ in range(_EVENT_LOOP_TURNS):
            if every_piece_read.is_set():
                break
            await asyncio.sleep(0)
        every_piece_read_before_first_verdict.append(every_piece_read.is_set())

    streamed: Final = await _stream_through_ai_guard(
        {"streaming_scan_in_background": True},
        lambda _content, _earlier: False,
        before_verdict=hold_first_scan,
        on_piece=note_piece,
    )

    assert every_piece_read_before_first_verdict == [True]
    assert streamed.text == "".join(_PIECES)
    assert streamed.raised is None and streamed.error_frames == 0
    assert streamed.scans == ("".join(_PIECES[:5]), "".join(_PIECES))


@pytest.mark.asyncio
async def test_invalid_streaming_settings_keep_the_sampled_live_stream() -> None:
    streamed: Final = await _stream_through_ai_guard(
        {
            "streaming_buffer_until_moderated": "maybe",
            "streaming_end_of_stream_only": "maybe",
            "streaming_sampling_rate": 0,
            "streaming_buffer_release_on_scan": "maybe",
            "streaming_scan_in_background": "maybe",
        },
        _blocks_the_secret,
    )

    assert streamed.raised is None
    assert streamed.text == "".join(_PIECES[:4])
    assert streamed.scans == ("".join(_PIECES[:5]),)


def test_unset_streaming_settings_leave_every_consumer_default_in_place() -> None:
    guardrail: Final = initialize_guardrail(
        LitellmParams(guardrail="zscaler_ai_guard", mode="post_call", api_key="test_key", policy_id=1),
        {"guardrail_name": "zscaler-unset"},
    )
    consumer_default: Final = object()

    resolved: Final = {
        name: UnifiedLLMGuardrails().resolve_streaming_flag(guardrail, name, consumer_default)
        for name in _STREAMING_SETTINGS
    }

    assert [name for name, value in resolved.items() if value is not consumer_default] == []


@pytest.mark.asyncio
async def test_dashboard_lists_the_streaming_settings_for_zscaler() -> None:
    zscaler: Final = (await get_provider_specific_params())["zscaler_ai_guard"]

    assert isinstance(zscaler, dict)
    assert set(zscaler["optional_params"]["fields"]) == _STREAMING_SETTINGS
