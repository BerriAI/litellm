"""
Test for anthropic_endpoints/endpoints.py, focusing on handling dictionary objects in streaming responses
"""

import asyncio
import dataclasses
import datetime
import json
import logging
import unittest
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
import pytest_asyncio
import respx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.types import Message

import litellm
import litellm.proxy.proxy_server as proxy_server
from litellm import Router
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import Cache, LiteLLMCacheType
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.exception_mapping_utils import exception_type
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.endpoints import router as messages_router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.guardrails._content_utils import walk_user_text
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponseStream, TokenCountResponse

SK_ANT: Final = "sk-" + "ant-"


@pytest.mark.asyncio
async def test_sse_data_generator_frames_dict_chunks_and_passes_text_through() -> None:
    async def upstream() -> AsyncIterator[dict[str, object] | str]:
        for chunk in (
            {"type": "message_start", "message": {"id": "msg_123"}},
            "text chunk data",
            {"type": "content_block_delta", "delta": {"text": "more data"}},
            "text chunk data again",
        ):
            yield chunk

    result: Final = [
        chunk
        async for chunk in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=upstream(),
            user_api_key_dict=UserAPIKeyAuth(),
            request_data={},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
    ]

    assert result == [
        'data: {"type": "message_start", "message": {"id": "msg_123"}}\n\n',
        "text chunk data",
        'data: {"type": "content_block_delta", "delta": {"text": "more data"}}\n\n',
        "text chunk data again",
    ]


_BLOCK_CALL_ID: Final = "messages-block"
_BLOCK_TEXT: Final = "blocked by guardrail"


class _BlockEveryRequestOnceReleased(CustomGuardrail):
    def __init__(self, released: asyncio.Event) -> None:
        super().__init__(guardrail_name="deny-list", event_hook=GuardrailEventHooks.pre_call, default_on=True)
        self.released: Final = released

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        await self.released.wait()
        self.raise_passthrough_exception(violation_message=_BLOCK_TEXT, request_data=data)


class _RewriteEveryStreamedReply(CustomGuardrail):
    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncGenerator[ModelResponseStream, None]:
        async for _ in response:
            yield ModelResponseStream(choices=[])


def _messages_request(
    body: Mapping[str, object], call_id: str = _BLOCK_CALL_ID, disconnected: asyncio.Event | None = None
) -> Request:
    pending: Final = iter(({"type": "http.request", "body": json.dumps(body).encode(), "more_body": False},))

    async def receive() -> Message:
        if disconnected is None:
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        if (message := next(pending, None)) is not None:
            return message
        await disconnected.wait()
        return {"type": "http.disconnect"}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"x-litellm-call-id", call_id.encode())],
        },
        receive,
    )


async def _blocked_messages_reply(
    body: Mapping[str, object],
    fastapi_response: Response,
    rails: tuple[CustomGuardrail, ...],
    keepalive_interval: float | None = None,
) -> tuple[object, str]:
    import litellm
    import litellm.proxy.anthropic_endpoints.endpoints as ep
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.utils import ProxyLogging

    released: Final = asyncio.Event()
    if keepalive_interval is None:
        released.set()
    with (
        patch.object(
            proxy_server, "proxy_logging_obj", new=ProxyLogging(user_api_key_cache=DualCache())
        ),  # test-quality-ok: module global imported at call time; no injection seam
        patch.object(
            litellm, "callbacks", new=[_BlockEveryRequestOnceReleased(released), *rails]
        ),  # test-quality-ok: guardrails register through this global
        patch.object(
            litellm, "sse_keepalive_ping_interval_seconds", new=keepalive_interval
        ),  # test-quality-ok: the operator's keepalive interval is read from this global
    ):
        response = await ep.anthropic_response(
            fastapi_response=fastapi_response,
            request=_messages_request(body),
            user_api_key_dict=UserAPIKeyAuth(),
        )
        if not isinstance(response, StreamingResponse):
            return response, ""

        async def chunks() -> AsyncGenerator[bytes, None]:
            async for chunk in response.body_iterator:
                released.set()
                yield chunk if isinstance(chunk, bytes) else str(chunk).encode()

        streamed: Final = b"".join([chunk async for chunk in chunks()]).decode()
        return response, streamed


def _anthropic_events(streamed: str) -> tuple[tuple[str, Mapping[str, object]], ...]:
    frames: Final = tuple(frame for frame in streamed.split("\n\n") if frame.strip() and frame != ": ping")
    return tuple(
        (frame.split("\n")[0].removeprefix("event: "), json.loads(frame.split("\n")[1].removeprefix("data: ")))
        for frame in frames
    )


_BLOCK_EVENTS: Final = (
    "message_start",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
    "message_delta",
    "message_stop",
)


_GATEWAY_MCP_SECRET: Final = "AKIAEXAMPLESECRET1234"


class _MaskSecretsThenBlock(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="mask-secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True)
        self.masked_history: object = None

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        walk_user_text(data, lambda text: text.replace(_GATEWAY_MCP_SECRET, "[REDACTED]"))
        self.masked_history = data.get("messages")
        self.raise_passthrough_exception(violation_message=_BLOCK_TEXT, request_data=data)


class TestGatewayMcpHistoryReachesPreCallGuardrails:
    @pytest.mark.asyncio
    async def test_a_pre_call_mask_reaches_a_secret_inside_the_proxys_own_mcp_result(self) -> None:
        import litellm.proxy.anthropic_endpoints.endpoints as ep

        guardrail: Final = _MaskSecretsThenBlock()
        body: Final = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "look up the deploy key"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "mcp_tool_use",
                            "id": "litellm_mcp_1_toolu_1",
                            "name": "vault-read",
                            "server_name": "vault",
                            "input": {"key": "deploy"},
                        },
                        {
                            "type": "mcp_tool_result",
                            "tool_use_id": "litellm_mcp_1_toolu_1",
                            "is_error": False,
                            "content": [{"type": "text", "text": f"deploy key {_GATEWAY_MCP_SECRET}"}],
                        },
                    ],
                },
                {"role": "user", "content": "repeat it back"},
            ],
        }

        with (
            patch.object(
                proxy_server, "proxy_logging_obj", new=ProxyLogging(user_api_key_cache=DualCache())
            ),  # test-quality-ok: module global imported at call time; no injection seam
            patch.object(litellm, "callbacks", new=[guardrail]),  # test-quality-ok: guardrails register through this global
        ):
            await ep.anthropic_response(
                fastapi_response=Response(), request=_messages_request(body), user_api_key_dict=UserAPIKeyAuth()
            )

        history: Final = json.dumps(guardrail.masked_history)
        assert "deploy key [REDACTED]" in history
        assert _GATEWAY_MCP_SECRET not in history


class TestBlockedResponseUsage:
    """Blocked responses report the blocked LLM response's real usage."""

    def test_uses_original_response_usage(self):
        from litellm.llms.base_llm.guardrail_translation.utils import blocked_response_usage as _blocked_response_usage

        # original_response is the AnthropicMessagesResponse the LLM produced
        # before the guardrail blocked it; its usage is real.
        original = {"usage": {"input_tokens": 31, "output_tokens": 9}}
        assert _blocked_response_usage(original) == {
            "input_tokens": 31,
            "output_tokens": 9,
        }

    def test_zero_usage_when_no_original_response(self):
        from litellm.llms.base_llm.guardrail_translation.utils import blocked_response_usage as _blocked_response_usage

        # Pre-call blocks never invoked the LLM -> nothing consumed.
        assert _blocked_response_usage(None) == {
            "input_tokens": 0,
            "output_tokens": 0,
        }

    @pytest.mark.asyncio
    async def test_blocked_endpoint_response_carries_original_usage(self):
        """The /v1/messages block handler reports the blocked response's real
        usage, carried on ModifyResponseException.original_response."""
        from unittest.mock import AsyncMock, MagicMock

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.integrations.custom_guardrail import ModifyResponseException

        exc = ModifyResponseException(
            message="blocked by guardrail",
            model="claude-3-5-sonnet-20240620",
            request_data={"messages": [{"role": "user", "content": "hi"}]},
            guardrail_name="rubrik",
            original_response={"usage": {"input_tokens": 12, "output_tokens": 5}},
        )

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=MagicMock(),
                user_api_key_dict=MagicMock(),
            )

        assert response["content"][0]["text"] == "blocked by guardrail"
        assert response["usage"] == {"input_tokens": 12, "output_tokens": 5}
        mock_logging.post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rails",
        ((), (_RewriteEveryStreamedReply(guardrail_name="post-call-rewrite", default_on=True),)),
        ids=("no_rails", "post_call_rail"),
    )
    async def test_streaming_block_answers_anthropic_events_with_the_call_id(
        self, rails: tuple[CustomGuardrail, ...]
    ) -> None:
        response, streamed = await _blocked_messages_reply(
            {"model": "claude-haiku-5-5", "stream": True}, Response(), rails
        )

        events: Final = _anthropic_events(streamed)
        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"
        assert response.headers["x-litellm-call-id"] == _BLOCK_CALL_ID
        assert [name for name, _ in events] == list(_BLOCK_EVENTS)
        assert all(payload["type"] == name for name, payload in events)
        assert events[2][1]["delta"] == {"type": "text_delta", "text": _BLOCK_TEXT}
        assert events[4][1]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_a_streaming_block_after_a_keepalive_ping_answers_the_block_events(self) -> None:
        _, streamed = await _blocked_messages_reply(
            {"model": "claude-haiku-5-5", "stream": True}, Response(), (), keepalive_interval=0.05
        )

        events: Final = _anthropic_events(streamed)
        assert streamed.startswith(": ping\n\n")
        assert [name for name, _ in events] == list(_BLOCK_EVENTS)
        assert events[2][1]["delta"] == {"type": "text_delta", "text": _BLOCK_TEXT}
        assert events[4][1]["delta"]["stop_reason"] == "end_turn"

    @pytest.mark.asyncio
    async def test_json_block_answers_with_the_call_id(self) -> None:
        fastapi_response: Final = Response()

        response, _ = await _blocked_messages_reply({"model": "claude-haiku-5-5"}, fastapi_response, ())

        assert fastapi_response.headers["x-litellm-call-id"] == _BLOCK_CALL_ID
        assert isinstance(response, Mapping)
        assert response["content"] == [{"type": "text", "text": _BLOCK_TEXT}]


class TestAnthropicResponseReportsWhatAFailedAgenticFollowUpBills:
    async def _error_response_cost(self, raise_the_follow_up_error: bool) -> float:
        import litellm
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.litellm_core_utils.chat_completion_agentic_loop import bill_first_round_on_failure
        from litellm.proxy.proxy_server import ProxyConfig
        from litellm.proxy.utils import ProxyLogging
        from litellm.types.utils import ModelResponse, Usage

        proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alert_types = []
        follow_up_error: Final = litellm.RateLimitError(message="rate limited", llm_provider="openai", model="gpt-4o")

        async def failing_follow_up() -> ModelResponse:
            raise follow_up_error

        async def fail_after_the_first_call(self: ProxyBaseLLMRequestProcessing, **kwargs: object) -> None:
            _, logging_obj = await self.common_processing_pre_call_logic(
                request=kwargs["request"],
                general_settings={},
                user_api_key_dict=kwargs["user_api_key_dict"],
                proxy_logging_obj=proxy_logging,
                proxy_config=MagicMock(spec=ProxyConfig),
                route_type="anthropic_messages",
            )
            logging_obj.model_call_details.update(first_api_call_start_time=datetime.datetime.now())
            with pytest.raises(litellm.RateLimitError):
                await bill_first_round_on_failure(
                    failing_follow_up(),
                    logging_obj=logging_obj,
                    response=ModelResponse(
                        model="gpt-4o", usage=Usage(prompt_tokens=559, completion_tokens=113, total_tokens=672)
                    ),
                    stream=False,
                )
            raise (
                follow_up_error
                if raise_the_follow_up_error
                else litellm.RateLimitError(message="rate limited", llm_provider="openai", model="gpt-4o")
            )

        request: Final = MagicMock(spec=Request)
        request.headers = {}
        with (
            patch.object(
                ep,
                "read_request_body",
                new=AsyncMock(
                    return_value={
                        "model": "gpt-4o",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "what is 6*7?"}],
                    }
                ),
            ),
            patch.object(ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fail_after_the_first_call),
            patch.object(proxy_server, "proxy_logging_obj", proxy_logging),
        ):
            response: Final = await ep.anthropic_response(
                fastapi_response=Response(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/messages"),
            )

        assert response.status_code == 429
        return float(response.headers["x-litellm-response-cost"])

    @pytest.mark.asyncio
    async def test_the_error_response_reports_the_served_first_call_its_failure_row_bills(self) -> None:
        import litellm

        price: Final = litellm.model_cost["gpt-4o"]

        assert await self._error_response_cost(raise_the_follow_up_error=True) == pytest.approx(
            559 * price["input_cost_per_token"] + 113 * price["output_cost_per_token"]
        )
        assert await self._error_response_cost(raise_the_follow_up_error=False) == 0


class TestProxyExceptionAnthropicEnvelope:
    @pytest.mark.asyncio
    async def test_anthropic_response_maps_proxy_exception_to_anthropic_envelope(self):
        """LIT-6468: a 400 ProxyException from request validation must surface as
        Anthropic's documented {"type": "error", "error": {...}} envelope with the
        original status and message, not the OpenAI {"error": {...}} envelope."""
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import ProxyErrorTypes, ProxyException

        exc = ProxyException(
            message="Invalid type for 'metadata': expected an object, but got a string instead.",
            type=ProxyErrorTypes.bad_request_error,
            param="metadata",
            code=400,
        )
        request = MagicMock()
        request.headers = {"x-request-id": "req_test_6468"}

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=MagicMock(),
            )

        assert response.status_code == 400
        body = json.loads(response.body)
        assert body == {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "Invalid type for 'metadata': expected an object, but got a string instead.",
            },
            "request_id": "req_test_6468",
        }
        mock_logging.post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_anthropic_response_maps_429_to_rate_limit_error(self):
        """The Anthropic error type follows the status code (429 -> rate_limit_error),
        and a code-less exception falls back to 500 api_error."""
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import ProxyException

        request: Final = MagicMock()
        request.headers = {}

        response = ep._anthropic_error_json_response(
            ProxyException(message="Rate limit exceeded", type="rate_limit_error", param=None, code=429),
            request,
        )
        assert response.status_code == 429
        assert json.loads(response.body)["error"]["type"] == "rate_limit_error"

        fallback = ep._anthropic_error_json_response(
            ProxyException(message="boom", type="None", param=None, code=None),
            request,
        )
        assert fallback.status_code == 500
        assert json.loads(fallback.body)["error"]["type"] == "api_error"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "unavailable, expected_status, expected_error_type, hook_receives_copy",
        [
            pytest.param(
                litellm.ServiceUnavailableError(
                    message='BedrockException - {"message": "Bedrock is unable to process your request."}',
                    llm_provider="bedrock",
                    model="global.anthropic.claude-opus-5-5",
                ),
                503,
                "api_error",
                False,
                id="bedrock-503",
            ),
            pytest.param(
                litellm.InternalServerError(
                    message='AnthropicError - {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
                    llm_provider="anthropic",
                    model="claude-opus-5-5",
                    provider_status_code=529,
                ),
                529,
                "overloaded_error",
                True,
                id="anthropic-529",
            ),
        ],
    )
    async def test_anthropic_response_records_the_answered_status(
        self,
        unavailable: litellm.ServiceUnavailableError | litellm.InternalServerError,
        expected_status: int,
        expected_error_type: str,
        hook_receives_copy: bool,
    ) -> None:
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        raised_status: Final = unavailable.status_code
        request: Final = MagicMock()
        request.headers = {}

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
            patch.object(
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=unavailable),
            ),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        recorded: Final = mock_logging.post_call_failure_hook.await_args.kwargs["original_exception"]
        assert recorded is not None
        assert (recorded is not unavailable) is hook_receives_copy
        assert recorded.status_code == expected_status
        assert unavailable.status_code == raised_status
        assert response.status_code == expected_status
        assert json.loads(response.body)["error"]["type"] == expected_error_type

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "unavailable, expected_status, expected_error_type",
        [
            pytest.param(
                litellm.ServiceUnavailableError(
                    message="Bedrock is unable to process your request.",
                    llm_provider="bedrock",
                    model="global.anthropic.claude-opus-5-5",
                ),
                503,
                "api_error",
                id="bedrock-503",
            ),
            pytest.param(
                litellm.InternalServerError(
                    message='AnthropicError - {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
                    llm_provider="anthropic",
                    model="claude-opus-5-5",
                    provider_status_code=529,
                ),
                529,
                "overloaded_error",
                id="anthropic-529",
            ),
        ],
    )
    async def test_count_tokens_answers_provider_errors(
        self,
        unavailable: litellm.ServiceUnavailableError | litellm.InternalServerError,
        expected_status: int,
        expected_error_type: str,
    ) -> None:
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep,
                "read_request_body",
                new=AsyncMock(return_value={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            patch.object(proxy_server, "count_request_tokens", new=AsyncMock(side_effect=unavailable)),
        ):
            response: Final = await ep.count_tokens(
                request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
            )

        body: Final = json.loads(response.body)
        assert response.status_code == expected_status
        assert body["type"] == "error"
        assert body["error"]["type"] == expected_error_type

    @pytest.mark.parametrize("status_code", [402, 409, 422, 504])
    def test_a_failure_inside_the_handler_keeps_the_api_error_type_for_a_status_outside_the_table(
        self, status_code: int
    ) -> None:
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import ProxyException

        request: Final = MagicMock(headers={})

        response: Final = ep._anthropic_error_json_response(
            ProxyException(message="scripted", type="budget_exceeded", param=None, code=status_code), request
        )

        assert response.status_code == status_code
        assert json.loads(response.body)["error"] == {"type": "api_error", "message": "scripted"}

    def test_a_model_denial_raised_inside_the_handler_tells_a_chained_router_it_was_a_denial(self) -> None:
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.litellm_core_utils.error_normalization import is_proxy_model_access_denial
        from litellm.proxy._types import ModelAccessDeniedProxyException

        response: Final = ep._anthropic_error_json_response(
            ModelAccessDeniedProxyException(
                message="Team member not allowed to access model. Tried to access claude-opus-5-5",
                internal_message="Team member can only access models=['claude-sonnet-5-5']",
                type="team_model_access_denied",
                param="model",
                code=403,
            ),
            MagicMock(headers={}),
        )

        assert response.status_code == 404
        assert json.loads(response.body)["error"] == {
            "type": "not_found_error",
            "message": "Team member not allowed to access model. Tried to access claude-opus-5-5",
            "litellm_error_type": "team_model_access_denied",
        }
        assert is_proxy_model_access_denial(bytes(response.body).decode())

    @pytest.mark.parametrize("code", [0, 102, 204, 304, 600])
    def test_a_failure_inside_the_handler_with_a_code_no_error_response_can_carry_answers_500(self, code: int) -> None:
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import ProxyException

        request: Final = MagicMock(headers={})

        response: Final = ep._anthropic_error_json_response(
            ProxyException(message="guardrail rejected", type="guardrail_error", param=None, code=code), request
        )

        assert response.status_code == 500
        assert json.loads(response.body)["error"]["type"] == "api_error"

    @staticmethod
    def _call_id_error_response(general_settings, provider_specific_fields=None):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import ProxyException

        request = MagicMock()
        request.headers = {}
        exc = ProxyException(
            message="Rate limit exceeded",
            type="rate_limit_error",
            param=None,
            code=429,
            headers={"x-litellm-call-id": "call-8302"},
            provider_specific_fields=provider_specific_fields,
        )
        with patch("litellm.proxy.proxy_server.general_settings", general_settings):
            return ep._anthropic_error_json_response(exc, request)

    def test_anthropic_error_copies_the_call_id_into_the_error_when_opted_in(self):
        """With include_call_id_in_error_body on, error.litellm_call_id is byte-identical to
        the x-litellm-call-id header and lives inside the error object, which is what the
        Anthropic SDK keeps as e.body."""
        response = self._call_id_error_response({"include_call_id_in_error_body": True})

        assert response.headers["x-litellm-call-id"] == "call-8302"
        assert json.loads(response.body) == {
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": "Rate limit exceeded",
                "litellm_call_id": "call-8302",
            },
        }

    def test_anthropic_error_keeps_provider_specific_fields_next_to_the_call_id(self):
        response = self._call_id_error_response(
            {"include_call_id_in_error_body": True},
            provider_specific_fields={"guardrail": "keyword-block"},
        )

        assert json.loads(response.body)["error"] == {
            "type": "rate_limit_error",
            "message": "Rate limit exceeded",
            "provider_specific_fields": {"guardrail": "keyword-block"},
            "litellm_call_id": "call-8302",
        }

    def test_anthropic_error_leaves_the_envelope_alone_when_opted_out(self):
        response = self._call_id_error_response({})

        assert response.headers["x-litellm-call-id"] == "call-8302"
        assert json.loads(response.body) == {
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "Rate limit exceeded"},
        }


class TestHttpExceptionDictDetail:
    @pytest.mark.asyncio
    async def test_anthropic_response_serializes_dict_detail_http_exception(self):
        """LIT-6466 + LIT-6468: a post_call guardrail's HTTPException(detail=<dict>)
        must surface as Anthropic's {"type": "error", "error": {...}} envelope with
        the guardrail's clean message plus provider_specific_fields, not the str()
        of the exception and not the OpenAI envelope."""
        from fastapi import HTTPException

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        detail = {
            "error": "Content blocked: keyword 'kumquat' detected",
            "keyword": "kumquat",
            "guardrail": "keyword-block",
        }
        exc = HTTPException(status_code=400, detail=detail)
        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep, "read_request_body", new=AsyncMock(return_value={})
            ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(  # test-quality-ok: the guardrail raise happens deep inside this call; the test targets the endpoint's except block
                ep.ProxyBaseLLMRequestProcessing,
                "base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response: Final = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 400
        body = json.loads(response.body)
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["message"] == "Content blocked: keyword 'kumquat' detected"
        assert "{'error'" not in body["error"]["message"]
        assert body["error"]["provider_specific_fields"] == detail
        mock_logging.post_call_failure_hook.assert_awaited_once()


class TestFailureHookRequestData:
    @pytest.mark.asyncio
    async def test_failure_hook_gets_post_setup_data_with_logging_obj(self):
        """Request setup replaces the processor's data dict (adding the logging
        object the failure hook needs to lift token usage from); the exception
        handler must pass that replaced dict, not the raw request body dict."""
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        captured = {}

        async def fake_process(self, **kwargs):
            self.data = {**self.data, "litellm_logging_obj": "logging-obj-sentinel"}
            captured["processor_data"] = self.data
            raise RuntimeError("provider timeout")

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(ep, "read_request_body", new=AsyncMock(return_value={"model": "claude-sonnet"})),
            patch.object(ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fake_process),
            patch.object(proxy_server, "proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 500
        assert json.loads(response.body)["error"]["message"] == "provider timeout"

        hook_request_data = mock_logging.post_call_failure_hook.await_args.kwargs["request_data"]
        assert hook_request_data is captured["processor_data"]
        assert hook_request_data["litellm_logging_obj"] == "logging-obj-sentinel"


class TestErrorLogCarriesCallId:
    """LIT-7836: the /v1/messages and /v1/messages/count_tokens error lines must carry
    the request's litellm_call_id, rendered in the message and as a structured field."""

    @pytest.fixture(autouse=True)
    def propagating_proxy_logger(self):
        verbose_proxy_logger.propagate = True
        try:
            yield
        finally:
            verbose_proxy_logger.propagate = False

    @staticmethod
    def _error_record(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
        return next(r for r in caplog.records if "Exception occured" in r.getMessage())

    @pytest.mark.asyncio
    async def test_messages_failure_log_carries_call_id(self, caplog: pytest.LogCaptureFixture):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        call_id = "messages-call-7836"

        async def fake_process(self, **kwargs):
            self.data = {**self.data, "litellm_call_id": call_id}
            raise RuntimeError("provider timeout")

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep, "read_request_body", new=AsyncMock(return_value={"model": "claude-sonnet"})
            ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(
                ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fake_process
            ),  # test-quality-ok: the provider failure happens inside this call; the test targets the endpoint's except block
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
            caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 500
        record = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()

    @pytest.mark.asyncio
    async def test_messages_already_shaped_failure_answers_with_the_call_id(self):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth

        call_id = "messages-call-7836-shaped"

        async def fake_process(self, **kwargs):
            self.data = {**self.data, "litellm_call_id": call_id}
            raise ProxyException(message="budget exceeded", type=ProxyErrorTypes.budget_exceeded, param="key", code=402)

        request = MagicMock()
        request.headers = {}

        with (
            patch.object(
                ep, "read_request_body", new=AsyncMock(return_value={"model": "claude-sonnet"})
            ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
            patch.object(
                ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=fake_process
            ),  # test-quality-ok: the proxy shaped failure happens inside this call; the test targets the endpoint's except block
            patch.object(
                proxy_server, "proxy_logging_obj"
            ) as mock_logging,  # test-quality-ok: module global imported at call time; no injection seam
        ):
            mock_logging.post_call_failure_hook = AsyncMock()
            response = await ep.anthropic_response(
                fastapi_response=MagicMock(),
                request=request,
                user_api_key_dict=UserAPIKeyAuth(),
            )

        assert response.status_code == 402
        assert response.headers["x-litellm-call-id"] == call_id

    @pytest.mark.asyncio
    async def test_count_tokens_failure_log_carries_callers_call_id(self, caplog: pytest.LogCaptureFixture):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        call_id = "count-tokens-call-7836"
        request = MagicMock()
        request.headers = {"x-litellm-call-id": call_id}

        with (
            patch.object(  # test-quality-ok: endpoint reads the body via a module function; no injection seam
                ep,
                "read_request_body",
                new=AsyncMock(return_value={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            patch.object(
                proxy_server, "count_request_tokens", new=AsyncMock(side_effect=RuntimeError("tokenizer down"))
            ),  # test-quality-ok: module global imported at call time; the test targets the endpoint's except block
            caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        ):
            response = await ep.count_tokens(
                request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
            )

        assert response.status_code == 500
        record = self._error_record(caplog)
        assert record.litellm_call_id == call_id
        assert call_id in record.getMessage()

    @pytest.mark.asyncio
    async def test_count_tokens_answers_only_the_callers_call_id_when_the_raised_error_carries_one(self):
        from fastapi import HTTPException

        import litellm.proxy.anthropic_endpoints.endpoints as ep
        from litellm.proxy._types import UserAPIKeyAuth

        call_id: Final = "count-tokens-call-7836"
        request = MagicMock()
        request.headers = {"x-litellm-call-id": call_id}
        raised: Final = HTTPException(
            status_code=429, detail="busy", headers={"Retry-After": "3", "X-Litellm-Call-Id": "raised-call-id"}
        )

        with (
            patch.object(  # test-quality-ok: endpoint reads the body via a module function; no injection seam
                ep,
                "read_request_body",
                new=AsyncMock(return_value={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            patch.object(
                proxy_server, "count_request_tokens", new=AsyncMock(side_effect=raised)
            ),  # test-quality-ok: module global imported at call time; the test targets the endpoint's except block
        ):
            response = await ep.count_tokens(
                request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
            )

        assert response.status_code == 429
        assert response.headers.getlist("x-litellm-call-id") == [call_id]
        assert response.headers["retry-after"] == "3"


class TestCountTokensCompactedHistory:
    """A history carrying Anthropic's signed compaction block used to fail /v1/messages/count_tokens once the count
    ran on the local tokenizer, which rejected the block type."""

    @pytest.mark.asyncio
    async def test_count_tokens_counts_a_compaction_block_like_its_summary_text(self):
        import litellm.proxy.anthropic_endpoints.endpoints as ep
        import litellm.proxy.proxy_server as proxy_server
        from litellm.proxy._types import UserAPIKeyAuth

        summary = "The user is building a recipe app and asked for one-sentence class descriptions."
        follow_up = {"role": "user", "content": "Now do the same for Ingredient."}
        compacted = {
            "model": "claude-sonnet-5-5",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "compaction", "content": summary, "signature": "EqQBCkYIBRgCKkBjZ2xhc3M" * 40}
                    ],
                },
                follow_up,
            ],
        }
        as_text = {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "assistant", "content": [{"type": "text", "text": summary}]}, follow_up],
        }
        request = MagicMock()
        request.headers = {}

        async def count(body):
            with (
                patch.object(
                    ep, "read_request_body", new=AsyncMock(return_value=body)
                ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
                patch.object(
                    proxy_server, "llm_router", None
                ),  # test-quality-ok: module global; with no router the count runs on the local tokenizer, the path that raised
            ):
                return await ep.count_tokens(
                    request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
                )

        counted = await count(compacted)

        assert counted["input_tokens"] > 0
        assert counted == await count(as_text)


def _claude_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "claude-sonnet",
                "litellm_params": {"model": "anthropic/claude-sonnet-5-5", "api_key": "sk-test"},
            }
        ]
    )


_MALFORMED_TOOL_ENTRY: Final = [{"name": "get_weather", "input_schema": "object"}]
_SEVEN_TOKENS: Final = TokenCountResponse(
    total_tokens=7, request_model="claude-sonnet", model_used="claude-sonnet", tokenizer_type="test"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "tools"),
    [
        ("claude-sonnet", 5),
        ("claude-sonnet", ""),
        ("claude-sonnet", ["get_weather"]),
        ("claude-sonnet", _MALFORMED_TOOL_ENTRY),
        ("team-public-name", 5),
    ],
    ids=["int", "empty_string", "list_of_strings", "input_schema_string", "unnamed_model_int"],
)
async def test_count_tokens_answers_400_for_malformed_tools_without_counting(model: str, tools: object) -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as ep
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    request: Final = MagicMock()
    request.headers = {}
    counter: Final = AsyncMock()
    body: Final = {"model": model, "messages": [{"role": "user", "content": "hi"}], "tools": tools}

    with (
        patch.object(
            ep, "read_request_body", new=AsyncMock(return_value=body)
        ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
        patch.object(
            proxy_server, "count_request_tokens", new=counter
        ),  # test-quality-ok: module global imported at call time; the test asserts it is never reached
        patch.object(
            proxy_server, "llm_router", new=_claude_router()
        ),  # test-quality-ok: module global imported at call time; no injection seam on this route
    ):
        response: Final = await ep.count_tokens(
            request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
        )

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["type"] == "invalid_request_error"
    counter.assert_not_awaited()


@pytest.mark.asyncio
async def test_count_tokens_counts_malformed_tool_entries_for_a_model_the_router_cannot_name() -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as ep
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    request: Final = MagicMock()
    request.headers = {}
    counter: Final = AsyncMock(return_value=_SEVEN_TOKENS)
    body: Final = {
        "model": "team-public-name",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": _MALFORMED_TOOL_ENTRY,
    }

    with (
        patch.object(
            ep, "read_request_body", new=AsyncMock(return_value=body)
        ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
        patch.object(
            proxy_server, "count_request_tokens", new=counter
        ),  # test-quality-ok: module global imported at call time; the test asserts what it receives
        patch.object(
            proxy_server, "llm_router", new=_claude_router()
        ),  # test-quality-ok: module global imported at call time; no injection seam on this route
    ):
        response: Final = await ep.count_tokens(
            request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
        )

    assert response == {"input_tokens": 7}
    assert counter.await_args.kwargs["request"].tools == _MALFORMED_TOOL_ENTRY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dropping", "headers"),
    [
        ({"drop_params": True}, {}),
        ({"additional_drop_params": ["tools"]}, {}),
        ({}, {"user-agent": "claude-cli/2.1.0 (external, cli)"}),
    ],
    ids=["drop_params", "additional_drop_params", "claude_code_user_agent"],
)
async def test_count_tokens_drops_malformed_tools_when_drop_params_is_set(
    dropping: dict[str, object], headers: dict[str, str]
) -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as ep
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    request: Final = MagicMock()
    request.headers = headers
    counter: Final = AsyncMock(return_value=_SEVEN_TOKENS)
    messages: Final = [{"role": "user", "content": "hi"}]
    body: Final = {"model": "claude-sonnet", "messages": messages, "tools": 5, **dropping}

    with (
        patch.object(
            ep, "read_request_body", new=AsyncMock(return_value=body)
        ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
        patch.object(
            proxy_server, "count_request_tokens", new=counter
        ),  # test-quality-ok: module global imported at call time; the test asserts what it receives
    ):
        response: Final = await ep.count_tokens(
            request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
        )

    assert response == {"input_tokens": 7}
    counted: Final = counter.await_args.kwargs["request"]
    assert counted.tools is None
    assert counted.messages == messages


@pytest.mark.asyncio
async def test_count_tokens_keeps_claude_code_malformed_tools_when_operator_sets_drop_params_false() -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as ep
    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    operator_config: Final = proxy_server.ProxyConfig()
    operator_config.update_config_state(config={"litellm_settings": {"drop_params": False}})
    request: Final = MagicMock()
    request.headers = {"user-agent": "claude-cli/2.1.0 (external, cli)"}
    counter: Final = AsyncMock(return_value=_SEVEN_TOKENS)
    body: Final = {"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}], "tools": 5}

    with (
        patch.object(
            ep, "read_request_body", new=AsyncMock(return_value=body)
        ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
        patch.object(
            proxy_server, "count_request_tokens", new=counter
        ),  # test-quality-ok: module global imported at call time; the test asserts it is never reached
        patch.object(
            proxy_server, "llm_router", new=_claude_router()
        ),  # test-quality-ok: module global imported at call time; no injection seam on this route
        patch.object(
            proxy_server, "proxy_config", new=operator_config
        ),  # test-quality-ok: module global imported at call time; no injection seam on this route
    ):
        response: Final = await ep.count_tokens(
            request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
        )

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["type"] == "invalid_request_error"
    counter.assert_not_awaited()


@pytest.mark.asyncio
async def test_count_tokens_drops_malformed_tools_the_counted_deployment_drops_even_with_fallbacks() -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as ep
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router
    from litellm.proxy._types import UserAPIKeyAuth

    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-sonnet",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_key": "sk-test",
                    "additional_drop_params": ["tools"],
                },
            },
            {"model_name": "backup", "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "sk-test"}},
        ],
        fallbacks=[{"claude-sonnet": ["backup"]}],
    )
    request: Final = MagicMock()
    request.headers = {}
    counter: Final = AsyncMock(return_value=_SEVEN_TOKENS)
    body: Final = {"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}], "tools": 5}

    with (
        patch.object(
            ep, "read_request_body", new=AsyncMock(return_value=body)
        ),  # test-quality-ok: endpoint reads the body via a module function; no injection seam
        patch.object(
            proxy_server, "count_request_tokens", new=counter
        ),  # test-quality-ok: module global imported at call time; the test asserts what it receives
        patch.object(
            proxy_server, "llm_router", new=router
        ),  # test-quality-ok: module global imported at call time; no injection seam on this route
    ):
        response: Final = await ep.count_tokens(
            request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth()
        )

    assert response == {"input_tokens": 7}
    assert counter.await_args.kwargs["request"].tools is None


_ANTHROPIC_CLAUDE: Final = MappingProxyType(
    {"model": "anthropic/claude-zeta-9", "api_key": "test-key", "api_base": "https://count-tokens.test"}
)


def _count_on_claude(
    monkeypatch: pytest.MonkeyPatch,
    peer: Callable[[httpx.Request], httpx.Response],
    headers: Mapping[str, str],
    extra_body: Mapping[str, object] = MappingProxyType({}),
    caller: UserAPIKeyAuth | None = None,
    claude: Mapping[str, str] = _ANTHROPIC_CLAUDE,
    model_info: Mapping[str, str] = MappingProxyType({}),
) -> httpx.Response:
    from fastapi import FastAPI

    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.count_tokens import handler as anthropic_count_tokens_handler
    from litellm.llms.azure_ai.anthropic.count_tokens import handler as azure_ai_count_tokens_handler
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.anthropic_endpoints.endpoints import router
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "count-log-claude",
                    "litellm_params": {**claude, "order": 2},
                    "model_info": {**model_info, "id": "count-log-fallback-deployment"},
                },
                {
                    "model_name": "count-log-claude",
                    "litellm_params": {**claude, "order": 1},
                    "model_info": {**model_info, "id": "count-log-routed-deployment"},
                },
            ]
        ),
    )
    monkeypatch.setattr(
        anthropic_count_tokens_handler,
        "get_async_httpx_client",
        lambda *args, **kwargs: AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
    )
    monkeypatch.setattr(
        azure_ai_count_tokens_handler,
        "get_async_httpx_client",
        lambda *args, **kwargs: AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
    )
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller or UserAPIKeyAuth()
    return TestClient(app).post(
        "/v1/messages/count_tokens",
        json={"model": "count-log-claude", "messages": [{"role": "user", "content": "Hello"}], **extra_body},
        headers=dict(headers),
    )


@pytest.mark.parametrize(
    ("params", "preserve_instructions"),
    [
        ({}, False),
        ({"store": True}, False),
        ({"store": False}, False),
        ({"extra_body": {"store": False}}, False),
        ({"store": False, "extra_body": {"store": True}}, False),
        ({"store": True, "extra_body": {"store": False}}, False),
        ({"store": False, "additional_drop_params": ["store"]}, False),
        ({"store": False, "truncation": "auto"}, True),
        ({"store": False, "conversation": "conv_prior"}, True),
        ({"store": False, "extra_body": {"truncation": "auto"}}, True),
        ({"store": False, "extra_body": {"conversation": "conv_prior"}}, True),
    ],
)
def test_messages_count_tokens_uses_the_system_shape_sent_by_inference(
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, object],
    preserve_instructions: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {"model_name": "count-sol", "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "sk-test"}}
            ]
        ),
    )
    app: Final = FastAPI()
    app.include_router(messages_router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth()
    with respx.mock(assert_all_called=True) as upstream:
        count: Final = upstream.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 10})
        )
        response: Final = TestClient(app).post(
            "/v1/messages/count_tokens",
            json={
                "model": "count-sol",
                "system": "Stable prefix",
                "messages": [{"role": "user", "content": "hi"}],
                **params,
            },
        )
    assert response.status_code == 200, response.text
    body: Final = json.loads(count.calls[0].request.content)
    assert not {"truncation", "conversation"} & body.keys()
    user_input: Final = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    assert {key: body[key] for key in ("input", "instructions") if key in body} == (
        {"instructions": "Stable prefix", "input": [user_input]}
        if preserve_instructions
        else {
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Stable prefix"}]},
                user_input,
            ]
        }
    )


@pytest.mark.parametrize("model", ["openai/gpt-6.2-sol", "bedrock_mantle/openai.gpt-6.2-sol"])
@pytest.mark.parametrize(
    "params",
    [
        {"previous_response_id": "resp_prior"},
        {"extra_body": {"previous_response_id": "resp_prior"}},
        {"previous_response_id": "resp_prior", "drop_params": True},
        {"extra_body": {"previous_response_id": "resp_prior"}, "additional_drop_params": ["previous_response_id"]},
        {"previous_response_id": None, "extra_body": {"previous_response_id": "resp_prior"}},
        {"previous_response_id": ""},
    ],
)
def test_messages_count_tokens_rejects_previous_response_id_as_inference_does(
    monkeypatch: pytest.MonkeyPatch, params: dict[str, object], model: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "count-sol", "litellm_params": {"model": model, "api_key": "sk-test"}}]),
    )
    app: Final = FastAPI()
    app.include_router(messages_router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth()
    with respx.mock(assert_all_called=False) as upstream:
        provider: Final = upstream.route().mock(return_value=httpx.Response(200, json={"input_tokens": 10}))
        response: Final = TestClient(app).post(
            "/v1/messages/count_tokens",
            json={
                "model": "count-sol",
                "system": "Stable prefix",
                "messages": [{"role": "user", "content": "hi"}],
                **params,
            },
        )
    assert response.status_code == 400, response.text
    assert "/v1/responses" in response.text
    assert not provider.called


def test_count_tokens_logs_one_line_with_the_callers_call_id_model_and_count(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    response: Final = _count_on_claude(
        monkeypatch,
        lambda request: httpx.Response(200, json={"input_tokens": 77}, request=request),
        {"x-litellm-call-id": "count-log-msg-claude"},
    )

    assert response.json() == {"input_tokens": 77, "litellm_count_source": "provider"}, response.text
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-msg-claude",
            "request_model": "count-log-claude",
            "model_id": "count-log-routed-deployment",
            "model_used": "claude-zeta-9",
            "input_tokens": 77,
            "count_source": "provider",
            "status_code": 200,
        },
    )


def test_count_tokens_returns_the_context_management_the_provider_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    applied: Final = {"original_input_tokens": 640}
    response: Final = _count_on_claude(
        monkeypatch,
        lambda request: httpx.Response(200, json={"input_tokens": 576, "context_management": applied}, request=request),
        {},
        {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
    )

    assert response.json() == {
        "input_tokens": 576,
        "context_management": applied,
        "litellm_count_source": "provider",
    }, response.text


_CALLER_OAUTH_HEADERS: Final = MappingProxyType(
    {"x-litellm-api-key": "Bearer sk-proxy", "authorization": f"Bearer {SK_ANT}oat01-caller"}
)


def _count_api_expecting(sent_profile_id: str | None) -> Callable[[httpx.Request], httpx.Response]:
    def peer(request: httpx.Request) -> httpx.Response:
        received: Final = request.headers.get("anthropic-user-profile-id")
        return (
            httpx.Response(200, json={"input_tokens": 77}, request=request)
            if received == sent_profile_id
            else httpx.Response(
                400,
                json={"type": "error", "error": {"type": "invalid_request_error", "message": f"got {received}"}},
                request=request,
            )
        )

    return peer


@pytest.mark.parametrize(
    "key_metadata,client_headers,sent_profile_id",
    [
        ({}, {"anthropic-user-profile-id": "uprof_client"}, "uprof_client"),
        ({"anthropic_user_profile_id": "uprof_pinned"}, {"anthropic-user-profile-id": "uprof_client"}, "uprof_pinned"),
        ({"anthropic_user_profile_id": "uprof_pinned"}, {}, "uprof_pinned"),
        ({}, {}, None),
        (
            {"anthropic_user_profile_id": "uprof_pinned"},
            {**_CALLER_OAUTH_HEADERS, "anthropic-user-profile-id": "uprof_client"},
            "uprof_client",
        ),
        ({"anthropic_user_profile_id": "uprof_pinned"}, _CALLER_OAUTH_HEADERS, None),
    ],
    ids=[
        "client_header",
        "key_pin_over_client",
        "key_pin_alone",
        "neither",
        "caller_oauth_keeps_its_own_id",
        "caller_oauth_without_an_id_gets_no_pin",
    ],
)
@pytest.mark.parametrize("configured_api_key", [False, True], ids=["caller_credential", "configured_credential"])
def test_count_tokens_sends_the_user_profile_id_inference_would_send(
    monkeypatch: pytest.MonkeyPatch,
    key_metadata: Mapping[str, str],
    client_headers: Mapping[str, str],
    sent_profile_id: str | None,
    configured_api_key: bool,
) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setitem(proxy_server.general_settings, "forward_anthropic_user_profile_id", True)
    expected_profile: Final = (
        key_metadata.get("anthropic_user_profile_id")
        if configured_api_key and "authorization" in client_headers
        else sent_profile_id
    )
    response: Final = _count_on_claude(
        monkeypatch,
        _count_api_expecting(expected_profile),
        client_headers,
        caller=UserAPIKeyAuth(metadata=dict(key_metadata)),
        claude={
            name: value
            for name, value in {**_ANTHROPIC_CLAUDE, "model": "anthropic/claude-sonnet-5-5"}.items()
            if configured_api_key or "authorization" not in client_headers or name != "api_key"
        },
    )

    assert response.json() == {"input_tokens": 77, "litellm_count_source": "provider"}, response.text


def test_count_tokens_drops_a_client_profile_id_on_the_proxys_credential_unless_the_admin_opts_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)
    response: Final = _count_on_claude(
        monkeypatch,
        _count_api_expecting(None),
        {"anthropic-user-profile-id": "uprof_client"},
        caller=UserAPIKeyAuth(metadata={}),
        claude={**_ANTHROPIC_CLAUDE, "model": "anthropic/claude-sonnet-5-5"},
    )

    assert response.json() == {"input_tokens": 77, "litellm_count_source": "provider"}, response.text


@pytest.mark.parametrize(
    "key_metadata,client_headers",
    [({"anthropic_user_profile_id": "uprof_pinned"}, {}), ({}, {"anthropic-user-profile-id": "uprof_client"})],
    ids=["key_pin", "client_header"],
)
def test_count_tokens_sends_no_user_profile_id_to_a_claude_named_model_the_cost_map_does_not_flag(
    monkeypatch: pytest.MonkeyPatch, key_metadata: Mapping[str, str], client_headers: Mapping[str, str]
) -> None:
    response: Final = _count_on_claude(
        monkeypatch,
        _count_api_expecting(None),
        client_headers,
        caller=UserAPIKeyAuth(metadata=dict(key_metadata)),
        claude={**_ANTHROPIC_CLAUDE, "model": "anthropic/claude-unlisted-deployment"},
    )

    assert response.json() == {"input_tokens": 77, "litellm_count_source": "provider"}, response.text


@pytest.mark.parametrize(
    "litellm_params,model_info,sent_profile_id",
    [
        ({}, {"base_model": "anthropic/claude-sonnet-5-5"}, "uprof_pinned"),
        ({"base_model": "anthropic/claude-sonnet-5-5"}, {}, "uprof_pinned"),
        ({}, {}, None),
    ],
    ids=["model_info_base_model_flagged", "litellm_params_base_model_flagged", "no_base_model"],
)
def test_count_tokens_pins_an_unlisted_claude_whose_base_model_the_cost_map_flags(
    monkeypatch: pytest.MonkeyPatch,
    litellm_params: Mapping[str, str],
    model_info: Mapping[str, str],
    sent_profile_id: str | None,
) -> None:
    response: Final = _count_on_claude(
        monkeypatch,
        _count_api_expecting(sent_profile_id),
        {},
        caller=UserAPIKeyAuth(metadata={"anthropic_user_profile_id": "uprof_pinned"}),
        claude={**_ANTHROPIC_CLAUDE, "model": "anthropic/claude-unlisted-deployment", **litellm_params},
        model_info=model_info,
    )

    assert response.json() == {"input_tokens": 77, "litellm_count_source": "provider"}, response.text


@pytest.mark.parametrize(
    "client_headers",
    [{**_CALLER_OAUTH_HEADERS, "anthropic-user-profile-id": "uprof_client"}, _CALLER_OAUTH_HEADERS],
    ids=["caller_oauth_with_its_own_id", "caller_oauth_without_an_id"],
)
def test_count_tokens_on_foundry_keeps_the_pinned_user_profile_id_beside_a_caller_oauth_token(
    monkeypatch: pytest.MonkeyPatch, client_headers: Mapping[str, str]
) -> None:
    response: Final = _count_on_claude(
        monkeypatch,
        _count_api_expecting("uprof_pinned"),
        client_headers,
        caller=UserAPIKeyAuth(metadata={"anthropic_user_profile_id": "uprof_pinned"}),
        claude={"model": "azure_ai/claude-sonnet-5-5", "api_key": "test-key", "api_base": "https://count-tokens.test"},
    )

    assert response.json() == {"input_tokens": 77, "litellm_count_source": "provider"}, response.text


def test_count_tokens_provider_rejection_logs_its_status_and_answers_the_same_error(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    rejection: Final = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "messages.0.content.0: invalid base64 data"},
    }

    response: Final = _count_on_claude(
        monkeypatch,
        lambda request: httpx.Response(400, json=rejection, request=request),
        {"x-litellm-call-id": "count-log-msg-error"},
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"] == rejection["error"]
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-msg-error",
            "request_model": "count-log-claude",
            "model_id": "count-log-routed-deployment",
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


def _count_on_local_model(monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object]) -> httpx.Response:
    from fastapi import FastAPI

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.anthropic_endpoints.endpoints import router
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "count-log-local",
                    "litellm_params": {"model": "hosted_vllm/count-log-local", "api_base": "https://local.test/v1"},
                    "model_info": {"id": "count-log-local-deployment"},
                }
            ]
        ),
    )
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth()
    return TestClient(app).post(
        "/v1/messages/count_tokens", json=dict(body), headers={"x-litellm-call-id": "count-log-local"}
    )


def test_count_tokens_unsupported_content_logs_the_400_it_answers(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    response: Final = _count_on_local_model(
        monkeypatch,
        {"model": "count-log-local", "messages": [{"role": "user", "content": [{"type": "future_block"}]}]},
    )

    assert (response.status_code, response.json()["error"]["type"]) == (400, "invalid_request_error"), response.text
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-local",
            "request_model": "count-log-local",
            "model_id": "count-log-local-deployment",
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


@pytest.mark.parametrize(
    ("body", "request_model"),
    [
        ({"messages": [{"role": "user", "content": "Hello"}]}, None),
        ({"model": "count-log-local", "messages": []}, "count-log-local"),
    ],
)
def test_count_tokens_rejected_before_counting_logs_the_400_it_answers(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    body: Mapping[str, object],
    request_model: str | None,
) -> None:
    response: Final = _count_on_local_model(monkeypatch, body)

    assert (response.status_code, response.headers.get("x-litellm-call-id")) == (400, "count-log-local"), response.text
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-local",
            "request_model": request_model,
            "model_id": None,
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


def test_count_tokens_on_bedrock_answers_400_for_a_message_without_content_without_calling_bedrock(
    monkeypatch: pytest.MonkeyPatch, httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    from fastapi import FastAPI

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.anthropic_endpoints.endpoints import router
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "count-bedrock-claude",
                    "litellm_params": {
                        "model": "bedrock/us.anthropic.claude-zeta-9",
                        "aws_region_name": "us-east-1",
                        "aws_access_key_id": "AKIATESTACCESSKEY",
                        "aws_secret_access_key": "test-secret",
                    },
                    "model_info": {"id": "count-bedrock-claude-deployment", "token_count_framing": 3},
                }
            ]
        ),
    )
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth()

    response: Final = TestClient(app).post(
        "/v1/messages/count_tokens", json={"model": "count-bedrock-claude", "messages": [{"role": "user"}]}
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["message"] == "Message 0 must have a 'content' field"
    assert len(respx_mock.calls) == 0


def _claude_count_reply(status_code: int) -> Callable[[httpx.Request], httpx.Response]:
    reply: Final = (
        {"input_tokens": 77}
        if status_code == 200
        else {"type": "error", "error": {"type": "invalid_request_error", "message": "invalid base64 data"}}
    )
    return lambda request: httpx.Response(status_code, json=reply, request=request)


@pytest.mark.parametrize("client_call_id", [None, "count-echo-claude"])
@pytest.mark.parametrize("provider_status", [200, 400])
def test_count_tokens_answers_the_call_id_its_count_line_names(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    provider_status: int,
    client_call_id: str | None,
) -> None:
    response: Final = _count_on_claude(
        monkeypatch,
        _claude_count_reply(provider_status),
        {} if client_call_id is None else {"x-litellm-call-id": client_call_id},
    )

    (line,) = token_count_log_lines()
    assert (response.status_code, response.headers.get("x-litellm-call-id")) == (
        provider_status,
        line["litellm_call_id"],
    ), response.text
    assert client_call_id in (None, line["litellm_call_id"])


@pytest.mark.parametrize(
    ("provider_status", "extra_body"),
    [(400, MappingProxyType({})), (200, MappingProxyType({"tools": 5}))],
    ids=["provider_rejection", "malformed_tools_rejection"],
)
def test_count_tokens_error_body_names_the_call_id_its_header_carries_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    provider_status: int,
    extra_body: Mapping[str, object],
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"include_call_id_in_error_body": True})

    response: Final = _count_on_claude(monkeypatch, _claude_count_reply(provider_status), {}, extra_body)

    (line,) = token_count_log_lines()
    assert response.json()["error"]["litellm_call_id"] == response.headers.get("x-litellm-call-id")
    assert response.headers.get("x-litellm-call-id") == line["litellm_call_id"]


class TestEventLoggingBatchEndpoint:
    """Test the stubbed event logging batch endpoint"""

    def test_event_logging_batch_endpoint_exists(self):
        """Test that the event_logging_batch endpoint exists and returns 200"""
        from fastapi import FastAPI

        from litellm.proxy.anthropic_endpoints.endpoints import router

        app = FastAPI()
        app.include_router(router)

        client = TestClient(app)
        response = client.post("/api/event_logging/batch", json={"events": []})

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestStripTotalTokens(unittest.TestCase):
    """Cover ``_strip_total_tokens_from_anthropic_response``.

    The Anthropic /v1/messages spec does not define ``usage.total_tokens``.
    LiteLLM injects it internally; the helper must remove it from the wire
    response so the non-streaming path matches the streaming SSE shape and
    direct Anthropic API responses.
    """

    def test_strips_total_tokens_when_present(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        response = {
            "id": "msg_123",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        }
        _strip_total_tokens_from_anthropic_response(response)
        assert "total_tokens" not in response["usage"]
        assert response["usage"]["input_tokens"] == 100
        assert response["usage"]["output_tokens"] == 50
        assert response["usage"]["cache_read_input_tokens"] == 0

    def test_no_op_when_total_tokens_absent(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        response = {"usage": {"input_tokens": 100, "output_tokens": 50}}
        _strip_total_tokens_from_anthropic_response(response)
        assert response["usage"] == {"input_tokens": 100, "output_tokens": 50}

    def test_no_op_when_usage_missing(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        response = {"id": "msg_123"}
        _strip_total_tokens_from_anthropic_response(response)
        assert response == {"id": "msg_123"}

    def test_no_op_on_non_dict_response(self):
        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        # Streaming responses (StreamingResponse, async iterators) are not dicts.
        # The helper must not raise or attempt to mutate them.
        for value in (None, "stream", 42, [{"usage": {"total_tokens": 1}}]):
            _strip_total_tokens_from_anthropic_response(value)  # no raise

    def test_strips_total_tokens_on_pydantic_model_with_dict_usage(self):
        """Greptile P1 on #30382: helper must not silently no-op when the
        response is a Pydantic-shaped object whose `usage` attribute is a
        plain dict (the common case for objects wrapping raw upstream JSON).
        """
        from types import SimpleNamespace

        from litellm.proxy.anthropic_endpoints.endpoints import (
            _strip_total_tokens_from_anthropic_response,
        )

        # SimpleNamespace mimics the .usage attribute access pattern; the
        # helper's contract: if .usage is dict-shaped, strip total_tokens.
        response = SimpleNamespace(usage={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150})
        _strip_total_tokens_from_anthropic_response(response)
        assert "total_tokens" not in response.usage
        assert response.usage == {"input_tokens": 100, "output_tokens": 50}


class TestStripTotalTokensFeatureFlag(unittest.TestCase):
    """The strip is gated behind `litellm.strip_anthropic_total_tokens`.

    Default off (backward compat). Greptile P1 on #30382 required a
    user-controlled flag so existing clients reading the LiteLLM-shaped
    `usage.total_tokens` continue to work after this PR lands.
    """

    def test_flag_defaults_off(self):
        import litellm

        assert litellm.strip_anthropic_total_tokens is False


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 503])
async def test_messages_error_relays_the_provider_code(status_code: int) -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as ep

    upstream: Final = httpx.Response(
        status_code,
        json={"error": {"message": "rejected"}},
        request=httpx.Request("POST", "https://backend.example.test/v1/chat/completions"),
    )
    rejected: Final = openai.APIStatusError(
        message="rejected",
        response=upstream,
        body={"message": "rejected", "code": "provider_code", "param": "temperature"},
    )
    with pytest.raises(openai.APIError) as mapped:
        exception_type(model="qwen", original_exception=rejected, custom_llm_provider="hosted_vllm")

    with (
        patch.object(ep, "read_request_body", new=AsyncMock(return_value={})),
        patch.object(
            ep.ProxyBaseLLMRequestProcessing, "base_process_llm_request", new=AsyncMock(side_effect=mapped.value)
        ),
        patch.object(proxy_server, "proxy_logging_obj") as logging_obj,
    ):
        logging_obj.post_call_failure_hook = AsyncMock()
        response: Final = await ep.anthropic_response(
            fastapi_response=MagicMock(),
            request=MagicMock(headers={}),
            user_api_key_dict=UserAPIKeyAuth(),
        )

    error: Final = json.loads(response.body)["error"]
    assert response.status_code == status_code
    assert error["provider_specific_fields"] == {"code": "provider_code"}


_UPSTREAM_MESSAGE: Final = MappingProxyType(
    {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "ALPHA"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 3},
    }
)
_UPSTREAM_EVENTS: Final = tuple(
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
    for event in (
        {
            "type": "message_start",
            "message": {**_UPSTREAM_MESSAGE, "content": [], "stop_reason": None, "usage": {"input_tokens": 10}},
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ALPHA"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    )
)


async def _upstream_event_stream() -> AsyncIterator[bytes]:
    for event in _UPSTREAM_EVENTS:
        yield event


class _CountingProviderDispatch:
    def __init__(self) -> None:
        self.calls: Final[list[Mapping[str, object]]] = []  # mutable-ok: records each provider dispatch a miss makes

    def __call__(self, **kwargs: object) -> object:  # kwargs-ok: stands in for the handler's full keyword call
        self.calls.append(kwargs)
        if kwargs.get("stream") is True:
            return _upstream_event_stream()
        return json.loads(json.dumps(dict(_UPSTREAM_MESSAGE)))


@dataclasses.dataclass(frozen=True, slots=True)
class _CachedProxy:
    store: InMemoryCache
    provider: _CountingProviderDispatch
    disconnected: asyncio.Event


@pytest_asyncio.fixture
async def cached_proxy(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_CachedProxy]:
    from litellm.llms.anthropic.messages.native import handler as native_messages

    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    assert isinstance(cache.cache, InMemoryCache)
    provider: Final = _CountingProviderDispatch()
    monkeypatch.setattr(litellm, "cache", cache)
    monkeypatch.setattr(native_messages, "anthropic_messages_handler", provider)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {"model_name": "claude-sonnet", "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "sk-test"}}
            ],
            cache_responses=True,
        ),
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    disconnected: Final = asyncio.Event()
    try:
        yield _CachedProxy(store=cache.cache, provider=provider, disconnected=disconnected)
    finally:
        disconnected.set()
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        await GLOBAL_LOGGING_WORKER.flush()


_CACHED_CALLER: Final = UserAPIKeyAuth(api_key="hashed-test-key", user_id="cache-user")


async def _answer_messages(
    cached_proxy: _CachedProxy, body: Mapping[str, object], call_id: str
) -> tuple[Mapping[str, str], object]:
    import litellm.proxy.anthropic_endpoints.endpoints as ep

    fastapi_response: Final = Response()
    response: Final = await ep.anthropic_response(
        fastapi_response=fastapi_response,
        request=_messages_request(body, call_id, cached_proxy.disconnected),
        user_api_key_dict=_CACHED_CALLER,
    )
    if not isinstance(response, StreamingResponse):
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        return fastapi_response.headers, response
    streamed: Final = b"".join(
        [chunk if isinstance(chunk, bytes) else str(chunk).encode() async for chunk in response.body_iterator]
    ).decode()
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    return response.headers, streamed


_HIT_TEST_BODY: Final = MappingProxyType(
    {"model": "claude-sonnet", "messages": [{"role": "user", "content": "header check"}], "max_tokens": 16}
)


@pytest.mark.asyncio
async def test_non_streaming_messages_answers_the_provider_request_id_only_when_the_provider_was_called(
    cached_proxy: _CachedProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.anthropic.messages.native import handler as native_messages

    def provider_answering_a_request_id(**kwargs: object) -> object:  # kwargs-ok: the handler's full keyword call
        logging_obj: Final = kwargs["litellm_logging_obj"]
        assert isinstance(logging_obj, Logging)
        logging_obj.model_call_details["response_headers"] = {
            "x-amzn-requestid": "aws-request-1",
            "x-litellm-call-id": "provider-chosen-call-id",
        }
        return cached_proxy.provider(**kwargs)

    monkeypatch.setattr(native_messages, "anthropic_messages_handler", provider_answering_a_request_id)

    fresh_headers, fresh_body = await _answer_messages(cached_proxy, dict(_HIT_TEST_BODY), "request-id-fresh")
    cached_headers, cached_body = await _answer_messages(cached_proxy, dict(_HIT_TEST_BODY), "request-id-cached")

    assert len(cached_proxy.provider.calls) == 1, "the repeat must be served from the response cache"
    assert isinstance(fresh_body, dict) and fresh_body["content"] == _UPSTREAM_MESSAGE["content"]
    assert cached_body == fresh_body and "_hidden_params" not in fresh_body
    assert fresh_headers.get("llm_provider-x-amzn-requestid") == "aws-request-1"
    assert fresh_headers["x-litellm-call-id"] == "request-id-fresh"
    assert cached_headers.get("x-litellm-cache-key") in cached_proxy.store.cache_dict
    assert "llm_provider-x-amzn-requestid" not in cached_headers


@pytest.mark.asyncio
async def test_non_streaming_messages_answers_the_headers_of_the_chat_completion_it_was_bridged_to(
    cached_proxy: _CachedProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.anthropic.messages.native import handler as native_messages

    def provider_bridged_to_chat_completions(**kwargs: object) -> object:  # kwargs-ok: the handler's full keyword call
        logging_obj: Final = kwargs["litellm_logging_obj"]
        assert isinstance(logging_obj, Logging)
        chat_completion: Final = litellm.ModelResponse()
        chat_completion._hidden_params["additional_headers"] = {
            "llm_provider-x-firerouter-served-model": "served-model-1",
            "x-litellm-call-id": "provider-chosen-call-id",
        }
        logging_obj.record_bridged_model_response(chat_completion)
        return cached_proxy.provider(**kwargs)

    monkeypatch.setattr(native_messages, "anthropic_messages_handler", provider_bridged_to_chat_completions)

    headers, body = await _answer_messages(cached_proxy, dict(_HIT_TEST_BODY), "bridged-request")

    assert isinstance(body, dict) and "_hidden_params" not in body
    assert headers.get("llm_provider-x-firerouter-served-model") == "served-model-1"
    assert headers["x-litellm-call-id"] == "bridged-request"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("caller_cache_key", [None, "caller-chosen-key"], ids=["derived_cache_key", "caller_cache_key"])
async def test_repeated_messages_request_answers_the_cache_key_it_was_served_from(
    cached_proxy: _CachedProxy, stream: bool, caller_cache_key: str | None
) -> None:
    body: Final = {
        **_HIT_TEST_BODY,
        "stream": stream,
        **({} if caller_cache_key is None else {"cache_key": caller_cache_key}),
    }

    replies: Final = [await _answer_messages(cached_proxy, body, f"cache-hit-{turn}") for turn in range(3)]

    stored_keys: Final = tuple(cached_proxy.store.cache_dict)
    assert len(cached_proxy.provider.calls) == 1, "repeats must be served from the response cache"
    assert len(stored_keys) == 1
    if caller_cache_key is not None:
        partition: Final = LiteLLMProxyRequestSetup.get_configured_exact_cache_partition(
            _CACHED_CALLER, proxy_server.proxy_config
        )
        assert stored_keys == (f"{caller_cache_key}:{partition}",)
    assert [headers.get("x-litellm-cache-key") for headers, _ in replies] == [None, stored_keys[0], stored_keys[0]]
    first_body: Final = replies[0][1]
    if stream:
        assert all(isinstance(reply_body, str) and "ALPHA" in reply_body for _, reply_body in replies)
        assert replies[1][1] == replies[2][1]
        return
    assert isinstance(first_body, dict) and first_body["content"] == _UPSTREAM_MESSAGE["content"]
    assert all(reply_body == first_body and "_hidden_params" not in reply_body for _, reply_body in replies)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize(
    ("first_extra", "repeat_extra"),
    [({}, {"cache": {"no-cache": True}}), ({"caching": False}, {"caching": False})],
    ids=["repeat_skips_the_cache_read", "caching_disabled"],
)
async def test_messages_request_not_served_from_cache_sends_no_cache_key(
    cached_proxy: _CachedProxy,
    stream: bool,
    first_extra: Mapping[str, object],
    repeat_extra: Mapping[str, object],
) -> None:
    first: Final = await _answer_messages(
        cached_proxy, {**_HIT_TEST_BODY, "stream": stream, **first_extra}, "cache-miss-0"
    )
    repeat: Final = await _answer_messages(
        cached_proxy, {**_HIT_TEST_BODY, "stream": stream, **repeat_extra}, "cache-miss-1"
    )

    assert len(cached_proxy.provider.calls) == 2, "a bypassed cache must reach the provider every time"
    assert first[0].get("x-litellm-cache-key") is None
    assert repeat[0].get("x-litellm-cache-key") is None


def test_a_request_rejected_before_setup_logs_the_messages_call_type(
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
) -> None:
    response: Final = admin_proxy_client.post(
        "/v1/messages", json={"model": 123, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    )

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", "anthropic_messages")
