"""
Unit tests to verify that all providers support Responses API WebSocket mode.

Tests that:
1. All providers with ResponsesAPIConfig support websocket mode
2. Providers with native websocket support use direct connection
3. Providers without native websocket support use ManagedResponsesWebSocketHandler
"""

import asyncio
import itertools
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastapi import HTTPException

from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig
from litellm.llms.chatgpt.responses.transformation import ChatGPTResponsesAPIConfig
from litellm.llms.custom_llm import CustomLLM
from litellm.llms.databricks.responses.transformation import (
    DatabricksResponsesAPIConfig,
)
from litellm.llms.fireworks_ai.responses.transformation import (
    FireworksAIResponsesAPIConfig,
)
from litellm.llms.github_copilot.responses.transformation import (
    GithubCopilotResponsesAPIConfig,
)
from litellm.llms.hosted_vllm.responses.transformation import (
    HostedVLLMResponsesAPIConfig,
)
from litellm.llms.litellm_proxy.responses.transformation import (
    LiteLLMProxyResponsesAPIConfig,
)
from litellm.llms.manus.responses.transformation import ManusResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.openrouter.responses.transformation import (
    OpenRouterResponsesAPIConfig,
)
from litellm.llms.perplexity.responses.transformation import PerplexityResponsesConfig
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.llms.volcengine.responses.transformation import (
    VolcEngineResponsesAPIConfig,
)
from litellm.llms.xai.responses.transformation import XAIResponsesAPIConfig
from litellm.redis.stores.connection import RedisStores, connect
from litellm.redis.stores.router_usage import CounterIncrement, RouterUsageStore, UsageCounter
from litellm.router_python_host import PythonHost
from litellm.types.responses.streaming_websocket import ResponsesWebSocketRequestDefaults, ResponsesWsTurnHistory
from litellm.types.utils import GenericStreamingChunk

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.parallel_request_limiter_v3 import _PROXY_MaxParallelRequestsHandler_v3
    from litellm.responses.streaming_iterator import (
        ManagedResponsesWebSocketHandler,
        ResponsesWebSocketStreaming,
        ResponsesWsFrameGuard,
        ResponsesWsTurnAdmission,
    )
    from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck


class TestResponsesAPIWebSocketSupport:
    """Test that all providers have websocket support configured correctly"""

    def test_openai_supports_native_websocket(self):
        """OpenAI should support native websocket"""
        config = OpenAIResponsesAPIConfig()
        assert config.supports_native_websocket() is True, "OpenAI should support native websocket"

    def test_azure_supports_native_websocket(self):
        """Azure should support native websocket"""
        config = AzureOpenAIResponsesAPIConfig()
        assert config.supports_native_websocket() is True, "Azure should support native websocket"

    def test_azure_websocket_url_uses_v1_path(self):
        """Azure WebSocket URL must use /openai/v1/responses (no api-version)"""
        config = AzureOpenAIResponsesAPIConfig()
        url = config.get_websocket_url(
            api_base="https://myresource.cognitiveservices.azure.com",
            litellm_params={"api_version": "2025-04-01-preview"},
        )
        assert url == "wss://myresource.cognitiveservices.azure.com/openai/v1/responses"
        assert "api-version" not in url

    def test_azure_websocket_url_strips_existing_path(self):
        """api_base that already contains /openai/responses must be cleaned"""
        config = AzureOpenAIResponsesAPIConfig()
        url = config.get_websocket_url(
            api_base="https://myresource.cognitiveservices.azure.com/openai/responses",
            litellm_params={},
        )
        assert url == "wss://myresource.cognitiveservices.azure.com/openai/v1/responses"

    def test_azure_websocket_url_strips_query_params(self):
        config = AzureOpenAIResponsesAPIConfig()
        url = config.get_websocket_url(
            api_base="https://myresource.cognitiveservices.azure.com/openai/responses?api-version=2024-05-01-preview",
            litellm_params={},
        )
        assert url == "wss://myresource.cognitiveservices.azure.com/openai/v1/responses"

    def test_azure_websocket_url_requires_api_base(self):
        config = AzureOpenAIResponsesAPIConfig()
        with pytest.raises(ValueError, match="api_base is required for Azure WebSocket"):
            config.get_websocket_url(api_base=None, litellm_params={})

    def test_azure_model_not_in_websocket_url(self):
        """Azure sends the model in the body, so it must not be appended to the URL"""
        assert AzureOpenAIResponsesAPIConfig().model_in_websocket_url() is False

    def test_openai_default_websocket_url_converts_scheme(self):
        """The base get_websocket_url default converts the HTTP endpoint to wss://"""
        config = OpenAIResponsesAPIConfig()
        url = config.get_websocket_url(api_base="https://api.openai.com/v1", litellm_params={})
        assert url == "wss://api.openai.com/v1/responses"

    def test_openai_model_in_websocket_url_default(self):
        assert OpenAIResponsesAPIConfig().model_in_websocket_url() is True

    def test_fireworks_ai_uses_managed_websocket(self):
        """Fireworks AI should use managed websocket handler"""
        assert FireworksAIResponsesAPIConfig().supports_native_websocket() is False, (
            "Fireworks AI should use managed websocket handler"
        )

    def test_xai_uses_managed_websocket(self):
        """XAI should use managed websocket handler"""
        config = XAIResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "XAI should use managed websocket handler"

    def test_github_copilot_uses_managed_websocket(self):
        """GitHub Copilot should use managed websocket handler"""
        config = GithubCopilotResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "GitHub Copilot should use managed websocket handler"

    def test_chatgpt_uses_managed_websocket(self):
        """ChatGPT should use managed websocket handler"""
        config = ChatGPTResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "ChatGPT should use managed websocket handler"

    def test_litellm_proxy_uses_managed_websocket(self):
        """LiteLLM Proxy should use managed websocket handler"""
        config = LiteLLMProxyResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "LiteLLM Proxy should use managed websocket handler"

    def test_volcengine_uses_managed_websocket(self):
        """VolcEngine should use managed websocket handler"""
        config = VolcEngineResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "VolcEngine should use managed websocket handler"

    def test_manus_uses_managed_websocket(self):
        """Manus should use managed websocket handler"""
        config = ManusResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "Manus should use managed websocket handler"

    def test_perplexity_uses_managed_websocket(self):
        """Perplexity should use managed websocket handler"""
        config = PerplexityResponsesConfig()
        assert config.supports_native_websocket() is False, "Perplexity should use managed websocket handler"

    def test_databricks_uses_managed_websocket(self):
        """Databricks should use managed websocket handler"""
        config = DatabricksResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "Databricks should use managed websocket handler"

    def test_openrouter_uses_managed_websocket(self):
        """OpenRouter should use managed websocket handler"""
        config = OpenRouterResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "OpenRouter should use managed websocket handler"

    def test_hosted_vllm_uses_managed_websocket(self):
        """Hosted vLLM should use managed websocket handler"""
        config = HostedVLLMResponsesAPIConfig()
        assert config.supports_native_websocket() is False, "Hosted vLLM should use managed websocket handler"


_BASE_INSTRUCTIONS: Final[dict[str, object]] = {
    "type": "message",
    "role": "developer",
    "content": [{"type": "input_text", "text": "You are a coding agent"}],
}
_SKILLS: Final[dict[str, object]] = {
    "type": "message",
    "role": "developer",
    "content": [{"type": "input_text", "text": "Skills you can use"}],
}
_NON_ASCII_SKILLS: Final[dict[str, object]] = {
    "type": "message",
    "role": "developer",
    "content": [{"type": "input_text", "text": "Compétences à utiliser, écrites en français"}],
}
_USER_TURN: Final[dict[str, object]] = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Hi"}],
}


async def _no_events() -> AsyncIterator[object]:
    return
    yield


def _managed_handler_on(websocket: MagicMock, guard: AsyncMock | None = None) -> "ManagedResponsesWebSocketHandler":
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

    return ManagedResponsesWebSocketHandler(
        websocket=websocket,
        model="bedrock_mantle/openai.gpt-5.5",
        logging_obj=Logging(
            model="bedrock_mantle/openai.gpt-5.5",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        ),
        litellm_metadata={"model_group": "gpt-5.5-mantle"},
        frame_guard=guard,
    )


def _frame_chained_to_last_ack(websocket: MagicMock, params: Mapping[str, object]) -> str:
    def chained(turn: Mapping[str, object]) -> Mapping[str, object]:
        if not websocket.send_text.call_args_list:
            return turn
        return {"previous_response_id": json.loads(websocket.send_text.call_args.args[0])["response"]["id"], **turn}

    nested: Final = params.get("response")
    return json.dumps(
        {"type": "response.create", **({"response": chained(nested)} if isinstance(nested, dict) else chained(params))}
    )


class TestManagedWebSocketHandlerIntegration:
    """Test that ManagedResponsesWebSocketHandler is properly integrated"""

    @pytest.mark.asyncio
    async def test_managed_handler_instantiation(self):
        """Test that ManagedResponsesWebSocketHandler can be instantiated"""
        from unittest.mock import MagicMock

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        mock_websocket = MagicMock()
        mock_logging_obj = Logging(
            model="test-model",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        )

        handler = ManagedResponsesWebSocketHandler(
            websocket=mock_websocket,
            model="test-model",
            logging_obj=mock_logging_obj,
            user_api_key_dict=None,
            litellm_metadata={},
            api_key="test-key",
            api_base="https://api.example.com",
            timeout=30.0,
            custom_llm_provider="test_provider",
        )

        assert handler.model == "test-model"
        assert handler.api_key == "test-key"
        assert handler.api_base == "https://api.example.com"
        assert handler.timeout == 30.0
        assert handler.custom_llm_provider == "test_provider"

    @pytest.mark.asyncio
    async def test_frame_alias_resolves_to_connection_model(self, monkeypatch):
        """
        A response.create frame that repeats the public model alias must reach
        litellm.aresponses with the router-resolved deployment model, not the
        raw alias (which fails in get_llm_provider). Regression for codex
        WebSocket sessions against managed providers like bedrock_mantle.
        """
        import json
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        captured: dict = {}

        async def fake_aresponses(*args, **kwargs):
            captured["model"] = kwargs.get("model")

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()

        handler = ManagedResponsesWebSocketHandler(
            websocket=mock_websocket,
            model="bedrock_mantle/openai.gpt-5.5",
            logging_obj=Logging(
                model="bedrock_mantle/openai.gpt-5.5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            litellm_metadata={"model_group": "gpt-5.5-mantle"},
        )

        frame = json.dumps(
            {
                "type": "response.create",
                "model": "gpt-5.5-mantle",
                "input": [],
            }
        )
        await handler._process_response_create(frame)

        assert captured["model"] == "bedrock_mantle/openai.gpt-5.5"

    @pytest.mark.asyncio
    async def test_managed_socket_runs_the_frame_guard_on_every_turn(self, monkeypatch):
        import json
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame, ManagedResponsesWebSocketHandler

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            body = json.loads(frame)
            if "forbidden" in body["input"]:
                raise ValueError("blocked by guardrail")
            return GuardedResponsesWsFrame(
                frame=json.dumps({**body, "input": body["input"].upper()}),
                guardrail_information=({"guardrail_name": "g", "guardrail_cost": 0.5},),
            )

        async def empty_stream():
            return
            yield {}

        aresponses: Final = AsyncMock(side_effect=lambda **kwargs: empty_stream())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-4-5",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            litellm_metadata={"user_api_key_hash": "k1"},
            frame_guard=guard,
        )

        await handler._process_response_create(json.dumps({"type": "response.create", "input": "say forbidden"}))
        await handler._process_response_create(json.dumps({"type": "response.create", "input": "hello"}))

        aresponses.assert_awaited_once()
        error_event: Final = json.loads(websocket.send_text.await_args_list[0].args[0])
        assert error_event["error"] == {"type": "invalid_request_error", "message": "blocked by guardrail"}
        sent: Final = aresponses.await_args.kwargs
        assert sent["input"] == "HELLO"
        assert sent["litellm_metadata"]["user_api_key_hash"] == "k1"
        assert sent["litellm_metadata"]["standard_logging_guardrail_information"] == [
            {"guardrail_name": "g", "guardrail_cost": 0.5}
        ]

    @pytest.mark.asyncio
    async def test_managed_socket_reports_a_turn_s_client_error_with_its_openai_type_code_and_param(self, monkeypatch):
        import json
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        not_found: Final = litellm.BadRequestError(
            message="Previous response with id 'resp_gone' not found.",
            model="anthropic/claude-sonnet-4-5",
            llm_provider="anthropic",
            body={
                "message": "Previous response with id 'resp_gone' not found.",
                "type": "invalid_request_error",
                "param": "previous_response_id",
                "code": "previous_response_not_found",
            },
        )
        monkeypatch.setattr(litellm, "aresponses", AsyncMock(side_effect=not_found))
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-4-5",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
        )

        await handler._process_response_create(
            json.dumps({"type": "response.create", "input": "hi", "previous_response_id": "resp_gone"})
        )

        error_event: Final = json.loads(websocket.send_text.await_args_list[-1].args[0])
        assert error_event["status"] == 400
        assert {key: error_event["error"][key] for key in ("type", "code", "param")} == {
            "type": "invalid_request_error",
            "code": "previous_response_not_found",
            "param": "previous_response_id",
        }

    @pytest.mark.asyncio
    async def test_managed_socket_unmasks_the_reply_with_the_frame_guard_s_pii_tokens(self, monkeypatch):
        import json
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame, ManagedResponsesWebSocketHandler

        presidio = _FakeWSGuardrail()

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            body = json.loads(frame)
            masked = await presidio.check_pii(body["input"], True, None, walk := {})
            return GuardedResponsesWsFrame(
                frame=json.dumps({**body, "input": masked}), pii_tokens=walk["metadata"]["pii_tokens"]
            )

        provider_saw: dict = {}

        async def fake_aresponses(**kwargs):
            provider_saw.update(kwargs)

            async def stream():
                yield {"type": "response.output_text.delta", "delta": "Sent to <EMAIL_ADDRESS_1>"}
                yield {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "output": [
                            {
                                "type": "message",
                                "content": [{"type": "output_text", "text": "Sent to <EMAIL_ADDRESS_1>"}],
                            }
                        ],
                    },
                }

            return stream()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-4-5",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            frame_guard=guard,
            guardrail_callbacks=[presidio],
        )

        await handler._process_response_create(
            json.dumps({"type": "response.create", "input": "email alice@example.com please"})
        )

        assert provider_saw["input"] == "email <EMAIL_ADDRESS_1> please"
        sent: Final = [json.loads(call.args[0]) for call in websocket.send_text.await_args_list]
        assert sent[0]["delta"] == "Sent to alice@example.com"
        assert sent[1]["response"]["output"][0]["content"][0]["text"] == "Sent to alice@example.com"

    @pytest.mark.asyncio
    async def test_http_handler_hands_the_frame_guard_to_a_managed_socket(self):
        import json
        from unittest.mock import AsyncMock, MagicMock

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        guard: Final = AsyncMock(side_effect=ValueError("blocked by guardrail"))
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=ConnectionError("client left"))

        await BaseLLMHTTPHandler().async_responses_websocket(
            model="anthropic/claude-sonnet-4-5",
            websocket=websocket,
            logging_obj=MagicMock(),
            responses_api_provider_config=None,
            first_message=json.dumps({"type": "response.create", "input": "say forbidden"}),
            frame_guard=guard,
        )

        guard.assert_awaited_once()
        error_event: Final = json.loads(websocket.send_text.await_args.args[0])
        assert error_event["error"]["message"] == "blocked by guardrail"

    @pytest.mark.parametrize("terminal_type", ["response.completed", "response.incomplete"])
    @pytest.mark.asyncio
    async def test_truncated_turn_is_kept_as_history_for_the_next_turn(self, monkeypatch, terminal_type: str):
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        terminal_response: Final = {
            "type": terminal_type,
            "response": {
                "id": "resp_turn1",
                "status": "incomplete" if terminal_type == "response.incomplete" else "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "PELICAN noted"}],
                    }
                ],
            },
        }

        async def first_stream():
            yield terminal_response

        async def empty_stream():
            return
            yield {}

        aresponses_mock: Final = AsyncMock(side_effect=(first_stream(), empty_stream()))
        monkeypatch.setattr(litellm, "aresponses", aresponses_mock)

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="bedrock_mantle/openai.gpt-5.5",
            logging_obj=Logging(
                model="bedrock_mantle/openai.gpt-5.5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            litellm_metadata={"model_group": "gpt-5.5-mantle"},
        )

        turn_one_user: Final[dict[str, object]] = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "My secret word is PELICAN"}],
        }
        turn_two_user: Final[dict[str, object]] = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "What is my secret word?"}],
        }
        turn_one_frame: Final = json.dumps({"type": "response.create", "input": [turn_one_user]})
        turn_two_frame: Final = json.dumps(
            {
                "type": "response.create",
                "previous_response_id": "resp_turn1",
                "input": [turn_two_user],
            }
        )

        await handler._process_response_create(turn_one_frame)
        await handler._process_response_create(turn_two_frame)

        expected_input: Final[list[dict[str, object]]] = [
            turn_one_user,
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "PELICAN noted"}],
            },
            turn_two_user,
        ]
        second_call_input: Final = aresponses_mock.call_args_list[1].kwargs["input"]
        assert second_call_input == expected_input, terminal_type

    @pytest.mark.parametrize(
        "call, answer",
        [
            (
                {"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_exec", "name": "exec", "input": "1 + 1"},
                {"type": "custom_tool_call_output", "call_id": "call_exec", "output": "2"},
            ),
            (
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_weather",
                    "name": "weather",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_weather", "output": "sunny"},
            ),
            (
                {
                    "type": "apply_patch_call",
                    "id": "apc_1",
                    "call_id": "call_patch",
                    "status": "completed",
                    "operation": {"type": "create_file", "path": "notes.txt", "diff": "+hi"},
                },
                {"type": "apply_patch_call_output", "call_id": "call_patch", "status": "completed", "output": "done"},
            ),
            (
                {
                    "type": "mcp_approval_request",
                    "id": "mcpr_1",
                    "server_label": "deepwiki",
                    "name": "read_wiki_structure",
                    "arguments": "{}",
                },
                {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True},
            ),
        ],
        ids=["custom_tool_call", "function_call", "apply_patch_call", "mcp_approval_request"],
    )
    @pytest.mark.asyncio
    async def test_next_turn_sends_the_provider_the_call_its_output_answers(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
        call: dict[str, object],
        answer: dict[str, object],
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[_provider_turn_answering((call,)), _provider_turn_answering(())]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "run it"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": [answer]}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        second_turn_input: Final = json.loads(provider.calls[1].request.read())["input"]
        assert second_turn_input[1:] == [call, answer]

    @pytest.mark.asyncio
    async def test_every_turn_sends_the_provider_the_deployments_own_copy_of_a_managed_file(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ) -> None:
        import base64

        import litellm
        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        managed_file_id: Final = (
            base64.urlsafe_b64encode(
                b"litellm_proxy:application/pdf;unified_id,owned;target_model_names,a,b"
                b";llm_output_file_id,file-on-a;llm_output_file_model_id,deployment-a"
            )
            .decode()
            .rstrip("=")
        )
        uploaded_for_a_only: Final = (
            base64.urlsafe_b64encode(
                b"litellm_proxy:application/pdf;unified_id,owned-too;target_model_names,a"
                b";llm_output_file_id,other-file-on-a;llm_output_file_model_id,deployment-a"
            )
            .decode()
            .rstrip("=")
        )
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[_provider_turn_answering(()), _provider_turn_answering(())]
        )

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            mapping: Final = {
                managed_file_id: {"deployment-a": "file-on-a", "deployment-b": "file-on-b"},
                uploaded_for_a_only: {"deployment-a": "other-file-on-a"},
            }
            return GuardedResponsesWsFrame(frame=frame, model_file_id_mapping=mapping if managed_file_id in frame else {})

        file_turn: Final = {
            "type": "response.create",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": managed_file_id},
                        {"type": "input_file", "file_id": uploaded_for_a_only},
                    ],
                }
            ],
        }
        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps(file_turn),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": "and again"}),
            ),
            None,
            {},
            api_key="sk-fake",
            frame_guard=guard,
            model_info={"id": "deployment-b"},
        )

        sent_file_ids: Final = [tuple(_input_file_ids(call.request)) for call in provider.calls]
        assert sent_file_ids == [("file-on-b", "other-file-on-a"), ("file-on-b", "other-file-on-a")]

    @pytest.mark.asyncio
    async def test_next_turn_leaves_out_items_no_later_turn_answers(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        unanswerable: Final = (
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "x"},
            },
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "deepwiki", "tools": []},
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "approval_request_id": "mcpr_nobody_approved",
                "server_label": "litellm",
                "name": "read_wiki_structure",
                "arguments": "{}",
                "output": "1 Overview",
            },
        )
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[_provider_turn_answering(unanswerable), _provider_turn_answering(())]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "run it"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": "thanks"}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        second_turn_input: Final = json.loads(provider.calls[1].request.read())["input"]
        assert [item.get("type") for item in second_turn_input] == ["message", "message"]

    @pytest.mark.parametrize(
        "malformed",
        [
            {"type": ["function_call"], "id": "fc_1"},
            {"type": "mcp_call", "id": "mcp_1", "approval_request_id": ["mcpr_1"]},
        ],
        ids=["list_type", "list_approval_request_id"],
    )
    @pytest.mark.asyncio
    async def test_next_turn_reaches_the_provider_after_a_malformed_output_item(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
        malformed: dict[str, object],
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[_provider_turn_answering((malformed,)), _provider_turn_answering(())]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "run it"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": "thanks"}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        second_turn_input: Final = json.loads(provider.calls[1].request.read())["input"]
        assert [item.get("type") for item in second_turn_input] == ["message", "message"]

    @pytest.mark.parametrize(
        ("terminal", "next_input", "expected_types"),
        [
            ("response.incomplete", "never mind", ["message", "message"]),
            (
                "response.incomplete",
                [{"type": "custom_tool_call_output", "call_id": "call_cut", "output": "1"}],
                ["message", "custom_tool_call", "custom_tool_call_output"],
            ),
            ("response.completed", "never mind", ["message", "custom_tool_call", "message"]),
        ],
        ids=["cut_off_and_skipped", "cut_off_and_answered", "completed_and_skipped"],
    )
    @pytest.mark.asyncio
    async def test_next_turn_sends_a_call_cut_off_by_an_incomplete_turn_only_when_it_answers_it(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
        terminal: str,
        next_input: object,
        expected_types: list[str],
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        call: Final = {
            "type": "custom_tool_call",
            "id": "ctc_1",
            "call_id": "call_cut",
            "name": "exec",
            "input": "printf 1",
            "status": "incomplete" if terminal == "response.incomplete" else "completed",
        }
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[_provider_turn_answering((call,), terminal), _provider_turn_answering(())]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "run it"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": next_input}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        second_turn_input: Final = json.loads(provider.calls[1].request.read())["input"]
        assert [item.get("type") for item in second_turn_input] == expected_types

    @pytest.mark.asyncio
    async def test_next_turn_keeps_a_search_the_provider_finished_before_an_incomplete_turn_ended(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        search: Final = (
            {
                "type": "tool_search_call",
                "id": "tsc_1",
                "call_id": "srvtoolu_1",
                "status": "completed",
                "execution": "server",
                "arguments": {"pattern": "exec"},
            },
            {
                "type": "tool_search_output",
                "id": "tso_1",
                "call_id": "srvtoolu_1",
                "status": "completed",
                "execution": "server",
                "tools": [],
            },
        )
        cut_off_call: Final = {
            "type": "custom_tool_call",
            "id": "ctc_1",
            "call_id": "call_cut",
            "name": "exec",
            "input": "printf 1",
            "status": "incomplete",
        }
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                _provider_turn_answering((*search, cut_off_call), "response.incomplete"),
                _provider_turn_answering(()),
            ]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "run it"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": "never mind"}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        second_turn_input: Final = json.loads(provider.calls[1].request.read())["input"]
        assert [item.get("type") for item in second_turn_input] == [
            "message",
            "tool_search_call",
            "tool_search_output",
            "message",
        ]

    @pytest.mark.asyncio
    async def test_turn_after_an_approved_mcp_call_sends_the_call_that_used_the_approval(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        approval_request: Final = {
            "type": "mcp_approval_request",
            "id": "mcpr_1",
            "server_label": "deepwiki",
            "name": "read_wiki_structure",
            "arguments": "{}",
        }
        approval: Final = {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": True}
        approved_call: Final = {
            "type": "mcp_call",
            "id": "mcp_1",
            "approval_request_id": "mcpr_1",
            "server_label": "deepwiki",
            "name": "read_wiki_structure",
            "arguments": "{}",
            "output": "1 Overview",
        }
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                _provider_turn_answering((approval_request,)),
                _provider_turn_answering((approved_call,)),
                _provider_turn_answering(()),
            ]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "read the wiki"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": [approval]}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": "thanks"}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        third_turn_input: Final = json.loads(provider.calls[2].request.read())["input"]
        assert third_turn_input[1:4] == [approval_request, approval, approved_call]

    @pytest.mark.asyncio
    async def test_next_turn_keeps_the_tool_search_the_provider_already_ran(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        search: Final = (
            {
                "type": "tool_search_call",
                "id": "tsc_1",
                "call_id": "srvtoolu_1",
                "status": "completed",
                "execution": "server",
                "arguments": {"pattern": "weather"},
            },
            {
                "type": "tool_search_output",
                "id": "tso_1",
                "call_id": "srvtoolu_1",
                "status": "completed",
                "execution": "server",
                "tools": [],
            },
        )
        call: Final = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_weather",
            "name": "weather",
            "arguments": "{}",
        }
        answer: Final = {"type": "function_call_output", "call_id": "call_weather", "output": "sunny"}
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[_provider_turn_answering((*search, call)), _provider_turn_answering(())]
        )

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(_memory_usage()),
            (
                json.dumps({"type": "response.create", "input": "weather in Paris?"}),
                json.dumps({"type": "response.create", "previous_response_id": "resp_turn", "input": [answer]}),
            ),
            None,
            {},
            api_key="sk-fake",
        )

        second_turn_input: Final = json.loads(provider.calls[1].request.read())["input"]
        assert second_turn_input[1:] == [*search, call, answer]

    @pytest.mark.asyncio
    async def test_warmup_frame_skips_provider_and_sends_synthetic_ack(self, monkeypatch):
        """
        A generate=false warmup frame (codex prewarm) carries empty input that
        managed HTTP providers reject. It must not call the provider, and should
        emit synthetic response.created/completed events so Codex can proceed.
        """
        import json
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        called = False

        async def fail_aresponses(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("provider must not be called for a warmup frame")

        monkeypatch.setattr(litellm, "aresponses", fail_aresponses)

        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()

        handler = ManagedResponsesWebSocketHandler(
            websocket=mock_websocket,
            model="bedrock_mantle/openai.gpt-5.5",
            logging_obj=Logging(
                model="bedrock_mantle/openai.gpt-5.5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            litellm_metadata={"model_group": "gpt-5.5-mantle"},
        )

        frame = json.dumps(
            {
                "type": "response.create",
                "model": "gpt-5.5-mantle",
                "generate": False,
                "input": [],
            }
        )
        await handler._process_response_create(frame)

        assert called is False
        assert mock_websocket.send_text.call_count == 2
        events = [json.loads(call.args[0]) for call in mock_websocket.send_text.call_args_list]
        assert events[0]["type"] == "response.created"
        assert events[0]["response"]["status"] == "in_progress"
        assert events[1]["type"] == "response.completed"
        assert events[1]["response"]["status"] == "completed"
        assert events[1]["response"]["output"] == []
        assert events[1]["response"]["model"] == "gpt-5.5-mantle"

    @pytest.mark.asyncio
    async def test_warmup_previous_response_id_not_forwarded_to_provider(self, monkeypatch):
        import json
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        captured: dict = {}

        async def fake_aresponses(*args, **kwargs):
            captured.update(kwargs)

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()

        handler = ManagedResponsesWebSocketHandler(
            websocket=mock_websocket,
            model="bedrock_mantle/openai.gpt-5.5",
            logging_obj=Logging(
                model="bedrock_mantle/openai.gpt-5.5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            litellm_metadata={"model_group": "gpt-5.5-mantle"},
        )

        await handler._process_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "model": "gpt-5.5-mantle",
                    "generate": False,
                    "input": [],
                }
            )
        )
        warmup_id = json.loads(mock_websocket.send_text.call_args_list[1].args[0])["response"]["id"]

        await handler._process_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "model": "gpt-5.5-mantle",
                    "previous_response_id": warmup_id,
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Hi"}],
                        }
                    ],
                }
            )
        )

        assert "previous_response_id" not in captured

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "warmups, expected_input",
        [
            ([{"input": [_BASE_INSTRUCTIONS]}], [_BASE_INSTRUCTIONS, _USER_TURN]),
            ([{"response": {"input": [_BASE_INSTRUCTIONS]}}], [_BASE_INSTRUCTIONS, _USER_TURN]),
            ([{"input": [_BASE_INSTRUCTIONS]}, {"input": [_SKILLS]}], [_BASE_INSTRUCTIONS, _SKILLS, _USER_TURN]),
            (
                [{"input": [_BASE_INSTRUCTIONS], "previous_response_id": "resp_this_socket_never_served"}],
                [_BASE_INSTRUCTIONS, _USER_TURN],
            ),
        ],
        ids=["flat-warmup", "nested-warmup", "warmup-chained-to-a-warmup", "warmup-chained-to-an-unserved-response"],
    )
    async def test_turn_continuing_from_a_warmup_sends_what_the_warmup_carried(
        self,
        monkeypatch: pytest.MonkeyPatch,
        warmups: list[dict[str, object]],
        expected_input: list[dict[str, object]],
    ) -> None:
        import litellm
        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame

        aresponses: Final = AsyncMock(side_effect=lambda **_: _no_events())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        guard: Final = AsyncMock(side_effect=lambda frame: GuardedResponsesWsFrame(frame=frame))
        websocket: Final = MagicMock(send_text=AsyncMock())
        handler: Final = _managed_handler_on(websocket, guard)

        for warmup in warmups:
            nested = warmup.get("response")
            await handler._process_response_create(
                _frame_chained_to_last_ack(
                    websocket,
                    {"response": {**nested, "generate": False}}
                    if isinstance(nested, dict)
                    else {**warmup, "generate": False},
                )
            )
        turn: Final[dict[str, object]] = {"input": [_USER_TURN]}
        await handler._process_response_create(
            _frame_chained_to_last_ack(websocket, {"response": turn} if "response" in warmups[-1] else turn)
        )

        sent_to_provider: Final = aresponses.call_args.kwargs
        assert sent_to_provider.get("input") == expected_input
        assert sent_to_provider.get("previous_response_id") is None
        guarded: Final = [json.loads(call.args[0]) for call in guard.call_args_list]
        assert [(frame.get("response") or frame)["input"] for frame in guarded] == [expected_input]

    @pytest.mark.asyncio
    async def test_turn_continuing_from_a_mid_session_warmup_keeps_the_earlier_turns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        reply: Final[dict[str, object]] = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello"}],
        }

        async def served_turn() -> AsyncIterator[object]:
            yield {"type": "response.completed", "response": {"id": "resp_first_turn", "output": [reply]}}

        aresponses: Final = AsyncMock(side_effect=lambda **_: served_turn())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        websocket: Final = MagicMock(send_text=AsyncMock())
        handler: Final = _managed_handler_on(websocket)

        for turn in ({"input": [_USER_TURN]}, {"input": [_SKILLS], "generate": False}, {"input": [_USER_TURN]}):
            await handler._process_response_create(_frame_chained_to_last_ack(websocket, turn))

        assert aresponses.call_args.kwargs["input"] == [_USER_TURN, reply, _SKILLS, _USER_TURN]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "chained, continued_warmup, provider_input",
        [
            (False, 2, [_BASE_INSTRUCTIONS, _USER_TURN]),
            (False, 0, None),
            (True, 2, None),
            (False, None, [_USER_TURN]),
        ],
        ids=[
            "newest-warmup-kept",
            "oldest-warmup-forgotten",
            "chain-reaches-a-forgotten-warmup",
            "warmup-of-another-connection-still-served",
        ],
    )
    async def test_connection_past_its_warmup_limit_acknowledges_every_warmup_and_refuses_turns_missing_input(
        self,
        monkeypatch: pytest.MonkeyPatch,
        chained: bool,
        continued_warmup: int | None,
        provider_input: list[dict[str, object]] | None,
    ) -> None:
        import litellm
        from litellm.responses import streaming_iterator

        warmup: Final[dict[str, object]] = {"generate": False, "input": [_BASE_INSTRUCTIONS]}
        monkeypatch.setattr(streaming_iterator, "_MAX_RETAINED_WARMUPS", 2)
        aresponses: Final = AsyncMock(side_effect=lambda **_: _no_events())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        websocket: Final = MagicMock(send_text=AsyncMock())
        handler: Final = _managed_handler_on(websocket)

        for _ in range(3):
            await handler._process_response_create(
                _frame_chained_to_last_ack(websocket, warmup)
                if chained
                else json.dumps({"type": "response.create", **warmup})
            )
        acks: Final = [json.loads(call.args[0]) for call in websocket.send_text.call_args_list]
        await handler._process_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "previous_response_id": "resp_warmup_issued_on_another_connection"
                    if continued_warmup is None
                    else acks[2 * continued_warmup + 1]["response"]["id"],
                    "input": [_USER_TURN],
                }
            )
        )

        assert [event["type"] for event in acks] == ["response.created", "response.completed"] * 3
        after_warmups: Final = [json.loads(call.args[0]) for call in websocket.send_text.call_args_list[len(acks) :]]
        assert [event["error"].get("code") for event in after_warmups if event["type"] == "error"] == (
            ["previous_response_not_found"] if provider_input is None else []
        )
        assert (aresponses.call_args.kwargs.get("input") if aresponses.called else None) == provider_input

    @pytest.mark.asyncio
    async def test_warmup_too_large_to_keep_is_acknowledged_and_leaves_the_warmups_already_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.responses import streaming_iterator

        kept: Final = json.dumps({"type": "response.create", "generate": False, "input": [_BASE_INSTRUCTIONS]})
        too_large: Final = json.dumps({"type": "response.create", "generate": False, "input": [_NON_ASCII_SKILLS]})
        monkeypatch.setattr(
            streaming_iterator,
            "_MAX_RETAINED_WARMUP_INPUT_BYTES",
            len(json.dumps([_NON_ASCII_SKILLS], ensure_ascii=False).encode()) - 1,
        )
        aresponses: Final = AsyncMock(side_effect=lambda **_: _no_events())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        websocket: Final = MagicMock(send_text=AsyncMock())
        handler: Final = _managed_handler_on(websocket)

        for warmup in (kept, too_large):
            await handler._process_response_create(warmup)
        acks: Final = [json.loads(call.args[0]) for call in websocket.send_text.call_args_list]
        for ack in (acks[3], acks[1]):
            await handler._process_response_create(
                json.dumps(
                    {"type": "response.create", "previous_response_id": ack["response"]["id"], "input": [_USER_TURN]}
                )
            )

        assert [event["type"] for event in acks] == ["response.created", "response.completed"] * 2
        after_warmups: Final = [json.loads(call.args[0]) for call in websocket.send_text.call_args_list[len(acks) :]]
        assert [(event["type"], event["error"].get("code")) for event in after_warmups] == [
            ("error", "previous_response_not_found")
        ]
        assert [call.kwargs.get("input") for call in aresponses.call_args_list] == [[_BASE_INSTRUCTIONS, _USER_TURN]]

    @pytest.mark.asyncio
    async def test_warmup_limit_counts_non_ascii_input_at_its_utf8_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import litellm
        from litellm.responses import streaming_iterator

        monkeypatch.setattr(
            streaming_iterator,
            "_MAX_RETAINED_WARMUP_INPUT_BYTES",
            len(json.dumps([_NON_ASCII_SKILLS], ensure_ascii=False).encode()),
        )
        aresponses: Final = AsyncMock(side_effect=lambda **_: _no_events())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        websocket: Final = MagicMock(send_text=AsyncMock())
        handler: Final = _managed_handler_on(websocket)

        await handler._process_response_create(
            json.dumps({"type": "response.create", "generate": False, "input": [_NON_ASCII_SKILLS]})
        )
        await handler._process_response_create(_frame_chained_to_last_ack(websocket, {"input": [_USER_TURN]}))

        assert aresponses.call_args.kwargs.get("input") == [_NON_ASCII_SKILLS, _USER_TURN]


class TestChunkTransformation:
    """Test chunk serialization and transformation for WebSocket streaming"""

    def test_serialize_chunk_with_dict(self):
        """Test serialization of dict chunks"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.created",
            "response": {"id": "resp_456", "status": "in_progress"},
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.created" in serialized
        assert "resp_456" in serialized

    def test_serialize_chunk_handles_invalid_json(self):
        """Test that chunks with circular references are handled"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        # Create object with circular reference
        obj = {"a": 1}
        obj["self"] = obj  # type: ignore

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(obj)
        assert serialized is None

    def test_extract_output_messages_with_text_content(self):
        """Test extraction of output messages with text content"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello world"}],
                    }
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 1
        assert messages[0]["type"] == "message"
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"][0]["text"] == "Hello world"

    def test_extract_output_messages_with_multiple_content_parts(self):
        """Test extraction with multiple content parts"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "Part 1. "},
                            {"type": "output_text", "text": "Part 2."},
                        ],
                    }
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 1
        assert messages[0]["content"][0]["text"] == "Part 1. Part 2."

    def test_extract_output_messages_with_function_calls(self):
        """Test that function calls are preserved"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    {
                        "type": "function_call",
                        "id": "call_123",
                        "call_id": "call_weather",
                        "name": "get_weather",
                        "arguments": '{"location": "Paris"}',
                    }
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 1
        assert messages[0]["type"] == "function_call"
        assert messages[0]["id"] == "call_123"
        assert messages[0]["name"] == "get_weather"

    def test_extract_output_messages_filters_empty_text(self):
        """Test that messages with empty text are filtered out"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": ""}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Valid text"}],
                    },
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 1
        assert messages[0]["content"][0]["text"] == "Valid text"

    def test_extract_output_messages_handles_non_dict_items(self):
        """Test that non-dict items are skipped"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    "invalid_string",
                    None,
                    123,
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Valid"}],
                    },
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 1
        assert messages[0]["content"][0]["text"] == "Valid"

    def test_input_to_messages_with_string(self):
        """Test conversion of string input to messages"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        messages = ManagedResponsesWebSocketHandler._input_to_messages("Hello world")
        assert len(messages) == 1
        assert messages[0]["type"] == "message"
        assert messages[0]["role"] == "user"
        assert messages[0]["content"][0]["type"] == "input_text"
        assert messages[0]["content"][0]["text"] == "Hello world"

    def test_input_to_messages_with_list(self):
        """Test conversion of list input to messages"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        input_list = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Question"}],
            }
        ]

        messages = ManagedResponsesWebSocketHandler._input_to_messages(input_list)
        assert len(messages) == 1
        assert messages[0]["type"] == "message"
        assert messages[0]["content"][0]["text"] == "Question"

    def test_input_to_messages_filters_non_dict_items(self):
        """Test that non-dict items in list input are filtered"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        input_list = [
            "invalid_string",
            None,
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Valid"}],
            },
        ]

        messages = ManagedResponsesWebSocketHandler._input_to_messages(input_list)
        assert len(messages) == 1
        assert messages[0]["content"][0]["text"] == "Valid"

    def test_input_to_messages_handles_empty_input(self):
        """Test that empty input returns empty list"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        assert ManagedResponsesWebSocketHandler._input_to_messages(None) == []
        assert ManagedResponsesWebSocketHandler._input_to_messages([]) == []
        assert ManagedResponsesWebSocketHandler._input_to_messages({}) == []


class TestUpdateProxyRequest:
    """Regression tests for ManagedResponsesWebSocketHandler._update_proxy_request.

    The managed WebSocket path calls ``litellm.aresponses(model=..., **call_kwargs)``.
    ``litellm_params`` is not a Responses API request field, so passing it as a
    top-level kwarg leaks it into the provider request body and providers that
    forbid extra inputs (e.g. Anthropic) reject the call with
    ``litellm_params: Extra inputs are not permitted``. The request-tracking data
    must ride along as ``proxy_server_request`` instead, which litellm consumes
    internally and never forwards to the provider.
    """

    def test_does_not_inject_litellm_params_kwarg(self):
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        call_kwargs = {
            "input": "hello",
            "store": True,
            "litellm_metadata": {
                "proxy_server_request": {"headers": {}, "body": {}},
            },
        }

        ManagedResponsesWebSocketHandler._update_proxy_request(call_kwargs, "anthropic/claude-sonnet-4-5")

        assert "litellm_params" not in call_kwargs
        assert call_kwargs["proxy_server_request"]["body"]["model"] == ("anthropic/claude-sonnet-4-5")
        assert call_kwargs["proxy_server_request"]["body"]["input"] == "hello"

    def test_proxy_server_request_matches_metadata(self):
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        call_kwargs = {
            "input": "hi",
            "litellm_metadata": {"proxy_server_request": {"body": {}}},
        }

        ManagedResponsesWebSocketHandler._update_proxy_request(call_kwargs, "gpt-4o")

        assert call_kwargs["proxy_server_request"] == call_kwargs["litellm_metadata"]["proxy_server_request"]


class TestWebSocketEventTypes:
    """Test that all WebSocket event types are properly handled with dict-based chunks"""

    def test_serialize_response_created_event_dict(self):
        """Test serialization of response.created event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.created",
            "response_id": "resp_123",
            "response": {
                "id": "resp_123",
                "object": "response",
                "status": "in_progress",
                "created_at": 1234567890,
            },
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.created" in serialized
        assert "resp_123" in serialized

    def test_serialize_response_in_progress_event_dict(self):
        """Test serialization of response.in_progress event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {"type": "response.in_progress", "response_id": "resp_123"}

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.in_progress" in serialized

    def test_serialize_output_item_added_event_dict(self):
        """Test serialization of response.output_item.added event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.output_item.added",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "item": {"type": "message", "role": "assistant"},
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.output_item.added" in serialized
        assert "msg_456" in serialized

    def test_serialize_output_text_delta_event_dict(self):
        """Test serialization of response.output_text.delta event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.output_text.delta",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello",
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.output_text.delta" in serialized
        assert "Hello" in serialized

    def test_serialize_output_text_done_event_dict(self):
        """Test serialization of response.output_text.done event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.output_text.done",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "content_index": 0,
            "text": "Hello world",
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.output_text.done" in serialized
        assert "Hello world" in serialized

    def test_serialize_content_part_done_event_dict(self):
        """Test serialization of response.content_part.done event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.content_part.done",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "Complete text"},
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.content_part.done" in serialized

    def test_serialize_output_item_done_event_dict(self):
        """Test serialization of response.output_item.done event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.output_item.done",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "item": {"type": "message", "role": "assistant", "status": "completed"},
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.output_item.done" in serialized
        assert "msg_456" in serialized

    def test_serialize_response_completed_event_dict(self):
        """Test serialization of response.completed event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.completed",
            "response_id": "resp_123",
            "response": {
                "id": "resp_123",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Done"}],
                    }
                ],
            },
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.completed" in serialized
        assert "resp_123" in serialized

    def test_serialize_response_failed_event_dict(self):
        """Test serialization of response.failed event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.failed",
            "response_id": "resp_123",
            "response": {
                "id": "resp_123",
                "status": "failed",
                "status_details": {"error": {"message": "Rate limit exceeded"}},
            },
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.failed" in serialized
        assert "Rate limit exceeded" in serialized

    def test_serialize_response_incomplete_event_dict(self):
        """Test serialization of response.incomplete event as dict"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.incomplete",
            "response_id": "resp_123",
            "response": {
                "id": "resp_123",
                "status": "incomplete",
                "status_details": {"reason": "max_output_tokens"},
            },
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.incomplete" in serialized
        assert "max_output_tokens" in serialized


class TestMultiTurnSessionHistory:
    """Test multi-turn conversation handling via session history"""

    def test_extract_output_messages_preserves_multiple_messages(self):
        """Test that multiple output messages are all preserved"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "First message"}],
                    },
                    {
                        "type": "function_call",
                        "id": "call_123",
                        "call_id": "call_weather",
                        "name": "get_weather",
                        "arguments": "{}",
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Second message"}],
                    },
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 3
        assert messages[0]["content"][0]["text"] == "First message"
        assert messages[1]["type"] == "function_call"
        assert messages[2]["content"][0]["text"] == "Second message"

    def test_input_to_messages_with_mixed_content_types(self):
        """Test input conversion with mixed content types"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        input_list = [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Question"},
                    {"type": "input_image", "image_url": "https://example.com/img.png"},
                ],
            }
        ]

        messages = ManagedResponsesWebSocketHandler._input_to_messages(input_list)
        assert len(messages) == 1
        assert len(messages[0]["content"]) == 2
        assert messages[0]["content"][0]["type"] == "input_text"
        assert messages[0]["content"][1]["type"] == "input_image"

    def test_extract_output_messages_with_mixed_text_types(self):
        """Test that both 'output_text' and 'text' types are extracted"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "Part 1"},
                            {"type": "text", "text": "Part 2"},
                        ],
                    }
                ],
            },
        }

        messages = ManagedResponsesWebSocketHandler._extract_output_messages(completed_event)
        assert len(messages) == 1
        assert messages[0]["content"][0]["text"] == "Part 1Part 2"

    def test_extract_response_id_from_completed_event(self):
        """Test extraction of response ID from completed event"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {
            "type": "response.completed",
            "response": {"id": "resp_abc123", "status": "completed"},
        }

        response_id = ManagedResponsesWebSocketHandler._extract_response_id(completed_event)
        assert response_id == "resp_abc123"

    def test_extract_response_id_handles_missing_response(self):
        """Test that missing response dict returns None"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        completed_event = {"type": "response.completed"}

        response_id = ManagedResponsesWebSocketHandler._extract_response_id(completed_event)
        assert response_id is None


class TestWebSocketErrorHandling:
    """Test error handling in WebSocket mode"""

    @pytest.mark.asyncio
    async def test_managed_handler_handles_invalid_json(self) -> None:
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
        )

        await handler._process_response_create("invalid json {{{")

        websocket.send_text.assert_called_once()
        error_event: Final = json.loads(websocket.send_text.call_args[0][0])
        assert error_event["status"] == 400
        assert error_event["error"]["type"] == "invalid_request_error"
        assert "Invalid JSON" in error_event["error"]["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "buffer_event",
        [
            {
                "type": "content_part_buffer.create",
                "buffer_id": "buf_1",
                "content": {"type": "input_audio", "format": {"type": "audio/wav"}},
            },
            {"type": "content_part_buffer.append", "buffer_id": "buf_1", "data": "UklGRg=="},
            {"type": "content_part_buffer.delete", "buffer_id": "buf_1"},
        ],
        ids=lambda event: event["type"],
    )
    async def test_managed_handler_answers_an_audio_buffer_first_frame_with_an_error_and_keeps_the_socket_open(
        self, buffer_event: dict[str, object]
    ) -> None:
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=RuntimeError("client went away"))
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            first_message=json.dumps(buffer_event),
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
        )

        assert await handler.run() is None

        websocket.send_text.assert_called_once()
        error_event: Final = json.loads(websocket.send_text.call_args[0][0])
        assert error_event["type"] == "error"
        assert error_event["status"] == 400
        assert error_event["error"]["type"] == "invalid_request_error"
        assert buffer_event["type"] in error_event["error"]["message"]
        websocket.receive_text.assert_awaited_once()
        websocket.close.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("provider_answer", "expected_status", "expected_type"),
        [
            (
                httpx.Response(400, json={"error": {"message": "bad input", "type": "invalid_request_error"}}),
                400,
                "invalid_request_error",
            ),
            (
                httpx.Response(429, json={"error": {"message": "slow down", "type": "rate_limit_error"}}),
                429,
                "rate_limit_exceeded",
            ),
            (
                httpx.Response(503, json={"error": {"message": "overloaded", "type": "server_error"}}),
                503,
                "server_error",
            ),
            (httpx.ConnectError("connection refused"), 500, "server_error"),
        ],
        ids=["400", "429", "503", "transport-error"],
    )
    async def test_provider_failure_frame_carries_the_http_status_the_failure_raised(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
        provider_answer: httpx.Response | httpx.ConnectError,
        expected_status: int,
        expected_type: str,
    ) -> None:
        """Codex ignores error frames without a top-level status and hangs until its idle timeout."""
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        provider: Final = respx_mock.post("https://provider.test/v1/responses").mock(side_effect=[provider_answer])
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="openai/gpt-6.2-sol",
            logging_obj=Logging(
                model="openai/gpt-6.2-sol",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            api_key="sk-fake",
            api_base="https://provider.test/v1",
        )

        await handler._process_response_create(json.dumps({"type": "response.create", "input": "hi"}))

        assert provider.call_count == 1
        websocket.send_text.assert_called_once()
        error_event: Final = json.loads(websocket.send_text.call_args[0][0])
        assert (error_event["type"], error_event["status"], error_event["error"]["type"]) == (
            "error",
            expected_status,
            expected_type,
        )

    @pytest.mark.asyncio
    async def test_unexpected_failure_reaching_run_sends_a_500_frame(self) -> None:
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        class _BrokenQuotaStore:
            async def enforce_project_io_token_quota_for_frame(
                self,
                user_api_key_dict: UserAPIKeyAuth | None,
                requested_model: str | None,
                estimated_input_tokens: int,
                estimated_output_tokens: int,
            ) -> None:
                raise RuntimeError("quota store down")

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            first_message=json.dumps({"type": "response.create", "input": "hi"}),
            quota_callbacks=[_BrokenQuotaStore()],
        )

        await handler.run()

        websocket.send_text.assert_called_once()
        assert json.loads(websocket.send_text.call_args[0][0]) == {
            "type": "error",
            "status": 500,
            "error": {"type": "server_error", "message": "Internal server error: quota store down"},
        }


class TestWebSocketProjectQuotaEnforcement:
    """VERIA regression: the connection-level pre-call hook only runs once,
    but a WebSocket connection accepts many response.create frames. Every
    frame must be checked against any registered project ITPM/OTPM quota
    callback, not just the first one."""

    @pytest.mark.asyncio
    async def test_managed_handler_blocks_frame_rejected_by_quota_callback(self, monkeypatch: pytest.MonkeyPatch):
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.exceptions import RateLimitError
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        aresponses_called = False

        async def fake_aresponses(*args, **kwargs):
            nonlocal aresponses_called
            aresponses_called = True

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

        quota_callback = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(
            side_effect=RateLimitError(message="project OTPM exceeded", llm_provider="", model="")
        )

        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()
        mock_logging_obj = Logging(
            model="test-model",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        )
        handler = ManagedResponsesWebSocketHandler(
            websocket=mock_websocket,
            model="test-model",
            logging_obj=mock_logging_obj,
            quota_callbacks=[quota_callback],
        )

        await handler._process_response_create(json.dumps({"type": "response.create", "input": "hi"}))

        quota_callback.enforce_project_io_token_quota_for_frame.assert_awaited_once()
        assert aresponses_called is False
        mock_websocket.send_text.assert_called_once()
        error_event = json.loads(mock_websocket.send_text.call_args[0][0])
        assert (error_event["status"], error_event["error"]["type"]) == (429, "rate_limit_exceeded")

    @pytest.mark.asyncio
    async def test_managed_handler_forwards_frame_allowed_by_quota_callback(self, monkeypatch: pytest.MonkeyPatch):
        from unittest.mock import AsyncMock, MagicMock

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        aresponses_called = False

        async def fake_aresponses(*args, **kwargs):
            nonlocal aresponses_called
            aresponses_called = True

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)

        quota_callback = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(return_value=None)

        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()
        mock_logging_obj = Logging(
            model="test-model",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        )
        handler = ManagedResponsesWebSocketHandler(
            websocket=mock_websocket,
            model="test-model",
            logging_obj=mock_logging_obj,
            quota_callbacks=[quota_callback],
        )

        await handler._process_response_create(json.dumps({"type": "response.create", "input": "hi"}))

        quota_callback.enforce_project_io_token_quota_for_frame.assert_awaited_once()
        assert aresponses_called is True

    @pytest.mark.asyncio
    async def test_native_handler_blocks_frame_rejected_by_quota_callback(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.exceptions import RateLimitError
        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        quota_callback = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(
            side_effect=RateLimitError(message="project OTPM exceeded", llm_provider="", model="")
        )

        mock_backend_ws = MagicMock()
        mock_backend_ws.send = AsyncMock()
        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()

        handler = ResponsesWebSocketStreaming(
            websocket=mock_websocket,
            backend_ws=mock_backend_ws,
            logging_obj=MagicMock(),
            authorized_model="gpt-4o",
            quota_callbacks=[quota_callback],
        )

        allowed = await handler._enforce_or_reject_frame(json.dumps({"type": "response.create", "input": "hi"}))

        assert allowed is None
        mock_backend_ws.send.assert_not_called()
        mock_websocket.send_text.assert_called_once()
        error_event = json.loads(mock_websocket.send_text.call_args[0][0])
        assert (error_event["status"], error_event["error"]["type"]) == (429, "rate_limit_exceeded")

    @pytest.mark.asyncio
    async def test_native_handler_runs_the_frame_guard_on_every_turn_and_bills_each_turn_its_own_guardrail_records(
        self,
    ):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame, ResponsesWebSocketStreaming

        def connection_logging():
            logging_obj = MagicMock()
            logging_obj.litellm_params = {
                "metadata": {
                    "standard_logging_guardrail_information": [{"guardrail_name": "admission", "guardrail_cost": 9.0}]
                }
            }
            logging_obj.model_call_details = {}
            logging_obj.copy_for_new_call.side_effect = lambda **_: connection_logging()
            return logging_obj

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            body = json.loads(frame)
            return GuardedResponsesWsFrame(
                frame=json.dumps({**body, "input": body["input"] + " [guarded]"}),
                guardrail_information=({"guardrail_name": "turn", "guardrail_cost": 0.1 * len(body["input"])},),
            )

        frames = [json.dumps({"type": "response.create", "input": text}) for text in ("hi", "hello")]
        mock_backend_ws = MagicMock()
        mock_backend_ws.send = AsyncMock()
        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()
        mock_websocket.receive_text = AsyncMock(side_effect=[frames[1], RuntimeError("client closed")])

        handler = ResponsesWebSocketStreaming(
            websocket=mock_websocket,
            backend_ws=mock_backend_ws,
            logging_obj=connection_logging(),
            first_message=frames[0],
            frame_guard=guard,
        )
        await handler.client_to_backend()

        sent = [json.loads(call.args[0]) for call in mock_backend_ws.send.call_args_list]
        assert [frame["input"] for frame in sent] == ["hi [guarded]", "hello [guarded]"]
        assert [
            turn.logging_obj.litellm_params["metadata"]["standard_logging_guardrail_information"]
            for turn in handler._open_turns
        ] == [
            [{"guardrail_name": "turn", "guardrail_cost": pytest.approx(0.2)}],
            [{"guardrail_name": "turn", "guardrail_cost": pytest.approx(0.5)}],
        ]

    @pytest.mark.asyncio
    async def test_native_handler_relays_an_audio_buffer_first_frame_unguarded_and_opens_no_turn(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame, ResponsesWebSocketStreaming

        guarded_types = []

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            guarded_types.append(json.loads(frame)["type"])
            return GuardedResponsesWsFrame(frame=frame)

        create_buffer = json.dumps(
            {
                "type": "content_part_buffer.create",
                "buffer_id": "buf_1",
                "content": {"type": "input_audio", "format": {"type": "audio/wav"}},
            }
        )
        turn = json.dumps(
            {
                "type": "response.create",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "content_part_buffer_reference", "buffer_id": "buf_1"}],
                    }
                ],
            }
        )
        mock_backend_ws = MagicMock()
        mock_backend_ws.send = AsyncMock()
        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()
        mock_websocket.receive_text = AsyncMock(side_effect=[turn, RuntimeError("client closed")])
        logging_obj = MagicMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        handler = ResponsesWebSocketStreaming(
            websocket=mock_websocket,
            backend_ws=mock_backend_ws,
            logging_obj=logging_obj,
            first_message=create_buffer,
            frame_guard=guard,
        )
        await handler.client_to_backend()

        assert [call.args[0] for call in mock_backend_ws.send.call_args_list] == [create_buffer, turn]
        assert guarded_types == ["response.create"]
        assert logging_obj.copy_for_new_call.call_count == 1
        mock_websocket.send_text.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_native_handler_drops_a_frame_the_guard_rejects_and_keeps_the_socket_open(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame, ResponsesWebSocketStreaming

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            if "forbidden" in frame:
                raise ValueError("turn guardrail blocked the request")
            return GuardedResponsesWsFrame(frame=frame)

        blocked = json.dumps({"type": "response.create", "input": "forbidden"})
        allowed = json.dumps({"type": "response.create", "input": "fine"})
        mock_backend_ws = MagicMock()
        mock_backend_ws.send = AsyncMock()
        mock_websocket = MagicMock()
        mock_websocket.send_text = AsyncMock()
        mock_websocket.receive_text = AsyncMock(side_effect=[allowed, RuntimeError("client closed")])
        logging_obj = MagicMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        handler = ResponsesWebSocketStreaming(
            websocket=mock_websocket,
            backend_ws=mock_backend_ws,
            logging_obj=logging_obj,
            first_message=blocked,
            frame_guard=guard,
        )
        await handler.client_to_backend()

        error_event = json.loads(mock_websocket.send_text.call_args[0][0])
        assert error_event["type"] == "error"
        assert error_event["error"] == {
            "type": "invalid_request_error",
            "message": "turn guardrail blocked the request",
        }
        assert [json.loads(call.args[0])["input"] for call in mock_backend_ws.send.call_args_list] == ["fine"]
        assert len(handler._open_turns) == 1

    @pytest.mark.asyncio
    async def test_native_handler_forwards_frame_allowed_by_quota_callback(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        quota_callback = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(return_value=None)

        handler = ResponsesWebSocketStreaming(
            websocket=MagicMock(),
            backend_ws=MagicMock(),
            logging_obj=MagicMock(),
            authorized_model="gpt-4o",
            quota_callbacks=[quota_callback],
        )

        allowed = await handler._enforce_or_reject_frame(json.dumps({"type": "response.create", "input": "hi"}))

        assert allowed is not None
        quota_callback.enforce_project_io_token_quota_for_frame.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("litellm_metadata", "limited_model"),
        [
            ({"model_group": "codex-model"}, "codex-model"),
            ({"deployment_model_name": "codex-model"}, "codex-model"),
            ({}, "gpt-6.1-sol"),
        ],
        ids=["model_group", "deployment_model_name", "authorized_model"],
    )
    async def test_native_handler_refuses_a_frame_over_the_project_itpm_limit_of_its_model_group(
        self, litellm_metadata: Mapping[str, str], limited_model: str
    ):
        handler, websocket = _native_handler_on_a_project_limit(
            {"model_itpm_limit": {limited_model: 100}}, litellm_metadata
        )

        quota_settlements: Final = await handler._enforce_or_reject_frame(
            json.dumps({"type": "response.create", "input": "long " * 400})
        )

        assert quota_settlements is None
        error_event: Final = json.loads(websocket.send_text.call_args[0][0])
        assert (error_event["status"], error_event["error"]["type"]) == (429, "rate_limit_exceeded")
        assert f"ws-project:{limited_model}" in error_event["error"]["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("frame", "refused"),
        [
            ({"type": "response.create", "input": "hi", "generate": False}, False),
            ({"type": "response.create", "response": {"input": "hi", "generate": False}}, False),
            ({"type": "response.create", "input": "hi"}, True),
        ],
        ids=["flat-warmup", "nested-warmup", "generating-turn"],
    )
    async def test_a_native_warmup_frame_holds_none_of_the_project_otpm_limit(
        self, frame: Mapping[str, object], refused: bool
    ):
        handler, websocket = _native_handler_on_a_project_limit(
            {"model_otpm_limit": {"codex-model": 1000}}, {"model_group": "codex-model"}
        )

        quota_settlements: Final = await handler._enforce_or_reject_frame(json.dumps(frame))

        assert (quota_settlements is None) is refused
        assert websocket.send_text.await_count == (1 if refused else 0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("max_output_tokens", [-200000, 0], ids=["negative", "zero"])
    async def test_a_frame_without_a_positive_max_output_tokens_holds_what_an_uncapped_frame_holds(
        self, max_output_tokens: int
    ):
        handler, websocket = _native_handler_on_a_project_limit(
            {"model_otpm_limit": {"codex-model": 1000}}, {"model_group": "codex-model"}
        )

        uncapped: Final = await handler._enforce_or_reject_frame(json.dumps({"type": "response.create", "input": "hi"}))
        capped: Final = await handler._enforce_or_reject_frame(
            json.dumps({"type": "response.create", "input": "hi", "max_output_tokens": max_output_tokens})
        )

        assert (uncapped, capped) == (None, None)
        assert websocket.send_text.await_count == 2


def _native_handler_on_a_project_limit(
    project_metadata: Mapping[str, Mapping[str, int]], litellm_metadata: Mapping[str, str]
) -> "tuple[ResponsesWebSocketStreaming, MagicMock]":
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.parallel_request_limiter_v3 import _PROXY_MaxParallelRequestsHandler_v3
    from litellm.proxy.utils import InternalUsageCache
    from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

    limiter: Final = _PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache()), model_group_resolver=lambda _: None
    )
    backend_ws: Final = MagicMock()
    backend_ws.send = AsyncMock()
    websocket: Final = MagicMock()
    websocket.send_text = AsyncMock()
    handler: Final = ResponsesWebSocketStreaming(
        websocket=websocket,
        backend_ws=backend_ws,
        logging_obj=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-ws-project-key",
            project_id="ws-project",
            project_metadata={name: dict(limits) for name, limits in project_metadata.items()},
        ),
        request_data={"litellm_metadata": dict(litellm_metadata)},
        authorized_model="gpt-6.1-sol",
        quota_callbacks=[limiter],
    )
    return handler, websocket


async def _project_session(
    monkeypatch: pytest.MonkeyPatch,
    relay: str,
    project_metadata: Mapping[str, Mapping[str, int]],
    client: "_ClientSocket",
    first_message: str,
    frame_guard: "ResponsesWsFrameGuard | None" = None,
) -> None:
    from unittest.mock import patch

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

    if relay == "native":
        provider: Final = _ProviderResponsesSocket()
        with patch("websockets.connect", provider.connect):
            await _routed_project_session(
                monkeypatch,
                "openai/gpt-6.3-astra",
                project_metadata,
                client,
                first_message,
                responses_ws_frame_guard=frame_guard,
            )
        return
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "ws-turn-llm", "custom_handler": _TwoOutputTokenTurns()}]
    )
    await ManagedResponsesWebSocketHandler(
        websocket=client,
        model="ws-turn-llm/turns",
        logging_obj=Logging(
            model="ws-turn-llm/turns",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        ),
        user_api_key_dict=_project_key(project_metadata),
        litellm_metadata={"model_group": "codex-model"},
        first_message=first_message,
        quota_callbacks=[_project_limiter()],
        frame_guard=frame_guard,
    ).run()


async def _routed_project_session(
    monkeypatch: pytest.MonkeyPatch,
    provider_model: str,
    project_metadata: Mapping[str, Mapping[str, int]],
    client: "_ClientSocket",
    first_message: str,
    **connection: object,
) -> None:
    import litellm
    from litellm import Router

    monkeypatch.setenv("LITELLM_RUST", "false")
    monkeypatch.setattr(litellm, "callbacks", [_project_limiter()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "codex-model",
                "litellm_params": {"model": provider_model, "api_key": "sk-fake"},
                "model_info": {"id": "ws-codex-dep"},
            }
        ],
    )
    await router._aresponses_websocket(
        model="codex-model",
        websocket=client,
        first_message=first_message,
        user_api_key_dict=_project_key(project_metadata),
        **connection,
    )


def _project_limiter() -> "_PROXY_MaxParallelRequestsHandler_v3":
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.hooks.parallel_request_limiter_v3 import _PROXY_MaxParallelRequestsHandler_v3
    from litellm.proxy.utils import InternalUsageCache

    return _PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache()), model_group_resolver=lambda _: None
    )


def _project_key(project_metadata: Mapping[str, Mapping[str, int]]) -> "UserAPIKeyAuth":
    from litellm.proxy._types import UserAPIKeyAuth

    return UserAPIKeyAuth(
        api_key="hashed-ws-project-key",
        project_id="ws-project",
        project_metadata={name: dict(limits) for name, limits in project_metadata.items()},
    )


_TURN_USAGE: Final = {"input_tokens": 20, "output_tokens": 15, "total_tokens": 35}


def _turn_frames() -> tuple[str, str, str]:
    return tuple(json.dumps({"type": "response.create", "input": word}) for word in ("one", "two", "three"))


def _admission_refusing_the_next_turn():
    from unittest.mock import AsyncMock

    from litellm.exceptions import RateLimitError

    return AsyncMock(side_effect=[RateLimitError(message="crossed budget", llm_provider="", model=""), {}])


class _TokenLimits:
    """A proxy hook whose per-turn token check answers each turn with the next outcome."""

    def __init__(self, *outcomes: Exception | None) -> None:
        self._outcomes: Final = iter(outcomes)
        self.checked: Final[list[tuple[object, str | None]]] = []

    async def enforce_token_limits_for_frame(self, user_api_key_dict: object, requested_model: str | None) -> None:
        self.checked.append((user_api_key_dict, requested_model))
        outcome: Final = next(self._outcomes)
        if outcome is not None:
            raise outcome


class _RoutingCheckBlockingEveryLaterTurn(CustomLogger):
    """A custom routing callback that admits the socket's opening and blocks every later turn with a 403."""

    def __init__(self) -> None:
        super().__init__()
        self._outcomes: Final = itertools.chain((None,), itertools.repeat(HTTPException(403, {"error": "blocked"})))

    async def async_pre_call_check(
        self, deployment: dict[str, object], parent_otel_span: "Span | None"
    ) -> dict[str, object] | None:
        outcome: Final = next(self._outcomes)
        if outcome is not None:
            raise outcome
        return None


class _TurnTokenReservations:
    """A proxy hook that reserves each turn's tokens and notes which reservations it was asked to give back."""

    def __init__(self) -> None:
        self._ids: Final = (f"reservation-{turn}" for turn in itertools.count(1))
        self.refunded: Final[list[str]] = []

    async def enforce_token_limits_for_frame(self, user_api_key_dict: object, requested_model: str | None) -> None:
        return None

    async def reserve_token_limits_for_turn(
        self,
        user_api_key_dict: object,
        requested_model: str | None,
        turn: Mapping[str, object],
        history: ResponsesWsTurnHistory,
    ) -> object:
        from litellm.litellm_core_utils.internal_call_metadata import SOCKET_TURN_TPM_RESERVATION_ID_KEY
        from litellm.types.responses.streaming_websocket import ResponsesWsTurnTokenReservation

        reservation_id: Final = next(self._ids)

        async def refund() -> None:
            self.refunded.append(reservation_id)

        return ResponsesWsTurnTokenReservation(
            metadata={SOCKET_TURN_TPM_RESERVATION_ID_KEY: reservation_id}, refund=refund
        )


def _out_of_tokens() -> Exception:
    from litellm.exceptions import RateLimitError

    return RateLimitError(message="key is out of tokens", llm_provider="", model="")


def _counters_unverifiable() -> Exception:
    from litellm.exceptions import ServiceUnavailableError

    return ServiceUnavailableError(message="counters could not be verified", llm_provider="litellm_proxy", model="")


_PAST_THE_TEAM_MODEL_SHARE: Final = "Team model_tpm_limit reached for ws-model and the model is saturated."


def _past_the_team_model_share() -> Exception:
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

    return ProxyRateLimitError(detail={"error": _PAST_THE_TEAM_MODEL_SHARE}, headers={"retry-after": "60"})


def _past_the_team_ptu_share() -> Exception:
    from litellm.litellm_core_utils.ptu_shares import PTUTeamCeiling
    from litellm.proxy.hooks.parallel_request_limiter_v3 import PTUShareExceededError

    return PTUShareExceededError(
        PTUTeamCeiling(model_group="ws-model", tpm_limit=3000, output_to_input_ratio=4.0, cached_input_ratio=0.0),
        3568,
    )


_TURN_REFUSALS: Final = pytest.mark.parametrize(
    "refusal, refusal_frame",
    [
        (_out_of_tokens(), (429, "rate_limit_exceeded", "litellm.RateLimitError: key is out of tokens")),
        (
            _counters_unverifiable(),
            (503, "server_error", "litellm.ServiceUnavailableError: counters could not be verified"),
        ),
        (_past_the_team_model_share(), (429, "rate_limit_exceeded", _PAST_THE_TEAM_MODEL_SHARE)),
        (
            _past_the_team_ptu_share(),
            (
                400,
                "invalid_request_error",
                "This request needs 3568 normalized tokens, more than your team's PTU share of ws-model allows in a "
                "minute (3000), so it can never be admitted. Lower max_tokens or shorten the prompt.",
            ),
        ),
    ],
    ids=["out-of-tokens", "counters-unverifiable", "past-the-team-model-share", "past-the-team-ptu-share"],
)


class _ClientSocket:
    """A client socket that, like Starlette's, stops receiving once the server closes it."""

    def __init__(self, *frames: str) -> None:
        self._frames: Final = iter(frames)
        self.sent: Final[list[dict[str, object]]] = []
        self.close_code: int | None = None

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def receive_text(self) -> str:
        frame: Final = next(self._frames, None)
        if self.close_code is not None or frame is None:
            raise RuntimeError("WebSocket is not connected")
        return frame

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.close_code = code


class _ClientLeavingOnTheFirstEvent(_ClientSocket):
    """A client socket that goes away as the turn's first event reaches it."""

    def __init__(self) -> None:
        super().__init__()
        self._left: Final = asyncio.Event()

    async def send_text(self, data: str) -> None:
        self._left.set()
        raise RuntimeError("WebSocket is not connected")

    async def receive_text(self) -> str:
        await self._left.wait()
        raise RuntimeError("WebSocket is not connected")


class _ClientLeavingAtTheDoneEvents(_ClientLeavingOnTheFirstEvent):
    """A client socket that reads the turn's deltas and goes away as its closing done events reach it."""

    async def send_text(self, data: str) -> None:
        if str(json.loads(data)["type"]).endswith(".done"):
            await super().send_text(data)
        self.sent.append(json.loads(data))


class _StalledClientSocket(_ClientSocket):
    """A client socket whose sends never finish, like a client that stopped reading."""

    def __init__(self, *frames: str) -> None:
        super().__init__(*frames)
        self.send_started: Final = asyncio.Event()

    async def send_text(self, data: str) -> None:
        self.send_started.set()
        await asyncio.Event().wait()


def _admission_crashing_the_next_turn():
    from unittest.mock import AsyncMock

    return AsyncMock(side_effect=[ValueError("custom check failed"), {}])


def _guard_blocking(word: str):
    from litellm.responses.streaming_iterator import GuardedResponsesWsFrame

    async def guard(frame: str) -> GuardedResponsesWsFrame:
        if word in json.loads(frame)["input"]:
            raise ValueError("blocked by guardrail")
        return GuardedResponsesWsFrame(frame=frame)

    return guard


def _guard_recording(bill_refusal: AsyncMock):
    from litellm.responses.streaming_iterator import GuardedResponsesWsFrame

    async def guard(frame: str) -> GuardedResponsesWsFrame:
        return GuardedResponsesWsFrame(
            frame=frame, guardrail_information=({"guardrail_cost": 0.5},), bill_refusal=bill_refusal
        )

    return guard


_OPENED_ON: Final = UsageCounter("global_router", "ws-dep", "openai/gpt-5-mini", "12-34", "otpm")
_TURNED_ON: Final = UsageCounter("global_router", "ws-dep", "openai/gpt-5-mini", "12-35", "otpm")
_OPENED_AT: Final = datetime(2026, 1, 1, 12, 34, 56, tzinfo=timezone.utc)
_TURNED_AT: Final = datetime(2026, 1, 1, 12, 35, 5, tzinfo=timezone.utc)
_WS_DEPLOYMENT: Final = {
    "litellm_params": {"model": "openai/gpt-5-mini", "otpm": 4096},
    "model_info": {"id": "ws-dep"},
}
_OTHER_USAGE: Final = 10
_OUTPUT_TOKENS_PER_TURN: Final = 2
_UPSTREAM_ERROR: Final = json.dumps({"type": "error", "error": {"type": "server_error", "message": "upstream failed"}})
_TURN_CREATED: Final = json.dumps({"type": "response.created", "response": {"id": "resp_turn"}})


def _turn_completed(
    input_tokens: int = 5,
    output_tokens: int = _OUTPUT_TOKENS_PER_TURN,
    instructions: str | None = None,
    cached_tokens: int | None = None,
) -> str:
    return json.dumps(
        {
            "type": "response.completed",
            "response": {
                "id": "resp_turn",
                "status": "completed",
                "output": [],
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    **({} if cached_tokens is None else {"input_tokens_details": {"cached_tokens": cached_tokens}}),
                },
                **({} if instructions is None else {"instructions": instructions}),
            },
        }
    )


async def _socket_opened_on(usage: RouterUsageStore) -> Mapping[str, object]:
    from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import async_admit_io_token_turn

    usage.increment_local(CounterIncrement(_OPENED_ON, _OTHER_USAGE, 60))
    usage.increment_local(CounterIncrement(_TURNED_ON, _OTHER_USAGE, 60))
    return await async_admit_io_token_turn(usage, _WS_DEPLOYMENT, _OPENED_AT, {"input": "one"})


def _turns_finish_at(monkeypatch: pytest.MonkeyPatch, finished_at: datetime) -> None:
    monkeypatch.setattr(
        "litellm.router_utils.pre_call_checks.io_token_rate_limit_check.get_utc_datetime", lambda: finished_at
    )


def _later_turns_admitted_through(usage: RouterUsageStore) -> "ResponsesWsTurnAdmission":
    from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import async_admit_io_token_turn

    return partial(async_admit_io_token_turn, usage, _WS_DEPLOYMENT, _TURNED_AT)


_ITPM_OPENED_ON: Final = UsageCounter("global_router", "ws-dep", "openai/gpt-5-mini", "12-34", "itpm")
_ITPM_DEPLOYMENT: Final = {
    "litellm_params": {"model": "openai/gpt-5-mini", "itpm": 40_000},
    "model_info": {"id": "ws-dep"},
}
_TURN_INPUT_TOKENS: Final = 1_000


def _turn_completed_reading_cache(cached_tokens: int) -> str:
    return json.dumps(
        {
            "type": "response.completed",
            "response": {
                "id": "resp_cached_turn",
                "status": "completed",
                "output": [],
                "usage": {
                    "input_tokens": _TURN_INPUT_TOKENS,
                    "input_tokens_details": {"cached_tokens": cached_tokens},
                    "output_tokens": _OUTPUT_TOKENS_PER_TURN,
                    "total_tokens": _TURN_INPUT_TOKENS + _OUTPUT_TOKENS_PER_TURN,
                },
            },
        }
    )


def _memory_usage() -> RouterUsageStore:
    return RouterUsageStore(connect(None).router_usage())


def _rate_limit_check(usage: RouterUsageStore) -> "ModelRateLimitingCheck":
    from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck

    return ModelRateLimitingCheck(usage=usage)


def _connection_logged_through(rate_limits: CustomLogger, opened_with: Mapping[str, object]) -> "Logging":
    import time

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import CallTypes

    connection: Final = Logging(
        model="gpt-5-mini",
        messages=[],
        stream=False,
        call_type=CallTypes.aresponses_websocket.value,
        start_time=time.time(),
        litellm_call_id="connection-call",
        function_id="connection-call",
        dynamic_async_success_callbacks=[rate_limits],
        dynamic_async_failure_callbacks=[rate_limits],
    )
    connection.update_environment_variables(
        litellm_params={"metadata": dict(opened_with), CallTypes.aresponses_websocket.value: True},
        optional_params={},
    )
    return connection


def _provider_turn_stream(_request: httpx.Request) -> httpx.Response:
    return _provider_turn_answering(())


def _input_file_ids(request: httpx.Request) -> Iterator[str]:
    for item in json.loads(request.read())["input"]:
        content = item.get("content")
        yield from (part["file_id"] for part in content if "file_id" in part) if isinstance(content, list) else ()


def _provider_turn_answering(
    output: tuple[dict[str, object], ...], terminal: str = "response.completed"
) -> httpx.Response:
    completed: Final = {
        "id": "resp_turn",
        "object": "response",
        "created_at": 1767271505,
        "status": "incomplete" if terminal == "response.incomplete" else "completed",
        "model": "gpt-5-mini",
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {"input_tokens": 5, "output_tokens": _OUTPUT_TOKENS_PER_TURN, "total_tokens": 7},
    }
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(
            f"event: {kind}\ndata: {json.dumps({'type': kind, 'response': completed})}\n\n"
            for kind in ("response.created", terminal)
        ),
    )


class _ProviderResponsesSocket:
    """A provider's native Responses socket that answers each ``response.create`` with a completed turn."""

    def __init__(self, reply: Callable[[], str] = _turn_completed) -> None:
        self.sent: Final[list[dict[str, object]]] = []
        self._reply: Final = reply
        self._replies: Final[asyncio.Queue[str]] = asyncio.Queue()

    def connect(self, _url: str, **_kwargs: object) -> "_ProviderResponsesSocket":
        return self

    async def __aenter__(self) -> "_ProviderResponsesSocket":
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        return None

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))
        await self._replies.put(self._reply())

    async def recv(self, decode: bool = False) -> str:
        return await self._replies.get()

    async def close(self) -> None:
        return None


class _TwoOutputTokenTurns(CustomLLM):
    def __init__(self, failing_turns: frozenset[int] = frozenset()) -> None:
        super().__init__()
        self._failing_turns: Final = failing_turns
        self._turns: Final = itertools.count(1)

    async def astreaming(self, *args: object, **kwargs: object) -> AsyncIterator[GenericStreamingChunk]:
        if next(self._turns) in self._failing_turns:
            raise RuntimeError("upstream failed")
        yield GenericStreamingChunk(
            text="hi",
            is_finished=True,
            finish_reason="stop",
            index=0,
            tool_use=None,
            usage={"prompt_tokens": 5, "completion_tokens": _OUTPUT_TOKENS_PER_TURN, "total_tokens": 7},
        )


async def _run_managed_relay(
    monkeypatch: pytest.MonkeyPatch,
    provider: CustomLLM,
    rate_limits: "ModelRateLimitingCheck",
    frames: tuple[str, ...],
    turn_admission: "ResponsesWsTurnAdmission | None",
    opened_with: Mapping[str, object],
) -> _ClientSocket:
    import litellm

    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "ws-turn-llm", "custom_handler": provider}])
    return await _relay_turns_to(monkeypatch, "ws-turn-llm/turns", rate_limits, frames, turn_admission, opened_with)


async def _relay_turns_to(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    rate_limits: "ModelRateLimitingCheck",
    frames: tuple[str, ...],
    turn_admission: "ResponsesWsTurnAdmission | None",
    opened_with: Mapping[str, object],
    **connection: object,
) -> _ClientSocket:
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler, drain_logging_tasks

    monkeypatch.setattr(litellm, "callbacks", [rate_limits])
    first, *later = frames
    websocket: Final = _ClientSocket(*later)
    handler: Final = ManagedResponsesWebSocketHandler(
        websocket=websocket,
        model=model,
        logging_obj=Logging(
            model=model,
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        ),
        litellm_metadata={"user_api_key_hash": "k1", **opened_with},
        first_message=first,
        turn_admission=turn_admission,
        **connection,
    )

    await handler.run()
    await drain_logging_tasks()
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)
    return websocket


def _refund_noting_errors_heard(
    websocket: _ClientSocket, failure: Exception | None = None
) -> tuple[AsyncMock, asyncio.Future[int]]:
    errors_heard: Final[asyncio.Future[int]] = asyncio.get_running_loop().create_future()

    def note_errors_heard(_input_tokens: int, _output_tokens: int) -> None:
        errors_heard.set_result(len(_errors(websocket)))
        if failure is not None:
            raise failure

    return AsyncMock(side_effect=note_errors_heard), errors_heard


def _errors(websocket: _ClientSocket) -> list[tuple[object, object]]:
    return [(frame.get("status"), frame["error"]) for frame in websocket.sent if frame.get("type") == "error"]


def _retry_afters(websocket: _ClientSocket) -> list[object]:
    return [
        headers.get("retry-after") if isinstance(headers := frame.get("headers"), dict) else None
        for frame in websocket.sent
        if frame.get("type") == "error"
    ]


_FIVE_HUNDRED_TOKEN_FRAME: Final = {"type": "response.create", "input": "x" * 1600, "max_output_tokens": 100}
_THREE_HUNDRED_TOKEN_FRAME: Final = {"type": "response.create", "input": "x" * 800, "max_output_tokens": 100}
_FOUR_HUNDRED_INPUT_TOKENS: Final = {"input": "x" * 1600}
_SERVED_TURN_USAGE: Final = (300, 200)
_TPM_KEY: Final = "hashed-tpm-limited-key"
_TPM_TEAM: Final = "tpm-limited-team"


class _ClientChainingOnEachReply(_ClientSocket):
    """Like Codex, a client that sends each later turn, or leaves, only once the socket answered its last turn,
    chained on the response id of a completed one."""

    def __init__(self, *turns: Callable[[str], str]) -> None:
        super().__init__()
        self._turns: Final = iter(turns)
        self._answers: Final[asyncio.Queue[str]] = asyncio.Queue()

    async def send_text(self, data: str) -> None:
        await super().send_text(data)
        event: Final = json.loads(data)
        if event.get("type") == "response.completed":
            self._answers.put_nowait(event["response"]["id"])
        if event.get("type") == "error":
            self._answers.put_nowait("")

    async def receive_text(self) -> str:
        answer: Final = await asyncio.wait_for(self._answers.get(), timeout=10)
        turn: Final = next(self._turns, None)
        if turn is None:
            raise RuntimeError("WebSocket is not connected")
        return turn(answer)


def _chained_on_the_reply(completed_id: str) -> str:
    return json.dumps({**_FIVE_HUNDRED_TOKEN_FRAME, "previous_response_id": completed_id})


def _chained_on_another_sockets_response(_completed_id: str) -> str:
    return json.dumps({**_FIVE_HUNDRED_TOKEN_FRAME, "previous_response_id": "resp_from_another_socket"})


_TWO_HUNDRED_TOKEN_INSTRUCTIONS: Final = "y" * 800


def _chained_on_the_reply_resending_its_instructions(completed_id: str) -> str:
    return json.dumps(
        {
            **_FIVE_HUNDRED_TOKEN_FRAME,
            "instructions": _TWO_HUNDRED_TOKEN_INSTRUCTIONS,
            "previous_response_id": completed_id,
        }
    )


def _provider_down() -> str:
    raise RuntimeError("provider down")


async def _relay_natively(
    websocket: _ClientSocket,
    first_message: str,
    user_api_key_dict: "UserAPIKeyAuth",
    served_turn: Callable[[], str],
    request_defaults: ResponsesWebSocketRequestDefaults | None = None,
) -> int:
    from unittest.mock import patch

    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

    provider: Final = _ProviderResponsesSocket(served_turn)
    config: Final = MagicMock(spec=OpenAIResponsesAPIConfig)
    config.supports_native_websocket.return_value = True
    config.model_in_websocket_url.return_value = True
    config.get_websocket_url.return_value = "wss://api.openai.com/v1/responses"
    config.validate_environment.return_value = {}
    logging_obj: Final = MagicMock()
    logging_obj.dispatch_success_handlers = AsyncMock()
    logging_obj.copy_for_new_call.return_value = logging_obj

    with patch("websockets.connect", provider.connect):
        await BaseLLMHTTPHandler().async_responses_websocket(
            model="gpt-4o",
            websocket=websocket,
            logging_obj=logging_obj,
            responses_api_provider_config=config,
            api_key="<API_KEY>",
            user_api_key_dict=user_api_key_dict,
            first_message=first_message,
            request_defaults=request_defaults,
        )
    return len(provider.sent)


async def _the_served_turn(_call: Mapping[str, object], served_turn: Callable[[], str]) -> AsyncIterator[object]:
    yield json.loads(served_turn())


async def _usage_logged_before_the_done_events(
    call: Mapping[str, object], served_turn: Callable[[], str]
) -> AsyncIterator[object]:
    import litellm
    from litellm.responses.streaming_iterator import spawn_logging_task
    from litellm.types.utils import ModelResponse, Usage

    completed: Final = json.loads(served_turn())
    usage: Final = completed["response"]["usage"]
    limiter: Final = litellm.callbacks[0]
    assert isinstance(limiter, CustomLogger)
    yield {"type": "response.output_text.delta", "delta": "ok"}
    _ = spawn_logging_task(
        asyncio.get_running_loop(),
        limiter.async_log_success_event(
            {
                "litellm_call_id": "managed-turn",
                "litellm_params": {"litellm_metadata": call["litellm_metadata"]},
                "standard_logging_object": {"metadata": {"user_api_key_hash": _TPM_KEY}, "hidden_params": {}},
            },
            ModelResponse(
                usage=Usage(
                    prompt_tokens=usage["input_tokens"],
                    completion_tokens=usage["output_tokens"],
                    total_tokens=usage["total_tokens"],
                )
            ),
            None,
            None,
        ),
        task_name="Chat completions stream success log",
    )
    yield {"type": "response.output_text.done", "text": "ok"}
    yield completed


async def _relay_managed(
    websocket: _ClientSocket,
    first_message: str,
    user_api_key_dict: "UserAPIKeyAuth",
    served_turn: Callable[[], str],
    deployment_params: Mapping[str, object] = MappingProxyType({}),
    answer: Callable[[Mapping[str, object], Callable[[], str]], AsyncIterator[object]] = _the_served_turn,
) -> int:
    from unittest.mock import patch

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

    provider_calls: Final[list[object]] = []

    async def provider_answering(*args: object, **kwargs: object) -> AsyncIterator[object]:
        provider_calls.append(kwargs.get("input"))
        return answer(kwargs, served_turn)

    with patch("litellm.aresponses", provider_answering):
        await BaseLLMHTTPHandler().async_responses_websocket(
            model="anthropic/claude-sonnet-4-5",
            websocket=websocket,
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="socket-open",
                function_id="test-func",
            ),
            responses_api_provider_config=None,
            user_api_key_dict=user_api_key_dict,
            litellm_metadata={"model_group": "gpt-4o"},
            first_message=first_message,
            **deployment_params,
        )
    return len(provider_calls)


_Relay: TypeAlias = Callable[[_ClientSocket, str, "UserAPIKeyAuth", Callable[[], str]], Awaitable[int]]
_RELAYS: Final = pytest.mark.parametrize("relay", [_relay_natively, _relay_managed], ids=["native", "managed"])


async def _relay_on_a_tpm_limited_key(
    monkeypatch: pytest.MonkeyPatch,
    relay: _Relay,
    websocket: _ClientSocket,
    first_message: str,
    tpm_limit: int,
    served_turn: Callable[[], str] = partial(_turn_completed, *_SERVED_TURN_USAGE),
    team_metadata: dict[str, object] | None = None,
    held_window: tuple[str, str] = ("api_key", _TPM_KEY),
    closed: bool = False,
) -> tuple[int, float]:
    import litellm
    from litellm.caching.dual_cache import DualCache
    from litellm.litellm_core_utils.socket_logging import collect_socket_logging
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.parallel_request_limiter_v3 import (
        PROXY_MaxParallelRequestsHandler_v3,
        get_or_create_request_stash,
    )
    from litellm.proxy.utils import InternalUsageCache
    from litellm.redis.stores.rate_limits import RateLimitScope

    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
    monkeypatch.setattr(litellm, "callbacks", [limiter])
    get_or_create_request_stash().owner_litellm_call_id = "socket-open"

    with collect_socket_logging() as socket_logging:
        turns_sent: Final = await relay(
            websocket,
            first_message,
            UserAPIKeyAuth(
                api_key=_TPM_KEY,
                tpm_limit=tpm_limit,
                team_id=None if team_metadata is None else _TPM_TEAM,
                team_metadata=team_metadata,
            ),
            served_turn,
        )
        _ = await socket_logging.finished()
        if closed:
            await socket_logging.give_back_unclaimed()

    held: Final = limiter.rate_limits.local((RateLimitScope(*held_window).counter("tokens"),))[0]
    return turns_sent, float(held or 0)


class _FollowUpClientSocket(_ClientSocket):
    """A client that continues its completed turn once, sending ``follow_up`` as the next input."""

    def __init__(self, follow_up: list[dict[str, object]]) -> None:
        super().__init__()
        self._follow_ups: Final = iter((follow_up,))

    async def receive_text(self) -> str:
        follow_up: Final = next(self._follow_ups, None)
        if self.close_code is not None or follow_up is None:
            raise RuntimeError("WebSocket is not connected")
        completed: Final = next(frame for frame in reversed(self.sent) if frame.get("type") == "response.completed")
        return json.dumps(
            {"type": "response.create", "previous_response_id": completed["response"]["id"], "input": follow_up}
        )


@pytest.mark.asyncio
async def test_a_bridged_follow_up_names_the_message_without_a_role_by_its_place_in_the_client_s_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "ws-turn-llm", "custom_handler": _TwoOutputTokenTurns()}]
    )
    websocket: Final = _FollowUpClientSocket([{"content": "And tomorrow?"}])
    handler: Final = ManagedResponsesWebSocketHandler(
        websocket=websocket,
        model="ws-turn-llm/turns",
        logging_obj=Logging(
            model="ws-turn-llm/turns",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        ),
        first_message=json.dumps({"type": "response.create", "input": "What is the weather in SF?"}),
    )

    await handler.run()

    assert [
        (status, error["param"], str(error["message"]).endswith("Missing required parameter: 'input[0].role'."))
        for status, error in _errors(websocket)
    ] == [(400, "input[0].role", True)]


_ITPM_350_DEPLOYMENT: Final = {
    "litellm_params": {"model": "openai/gpt-5-mini", "itpm": 350},
    "model_info": {"id": "ws-dep"},
}
_ITPM_350_USED: Final = 310
_INPUT_PAST_THE_ITPM_HEADROOM: Final = "Write one plain sentence about how the ocean tides follow the moon. " * 4
_LATER_TURN_SHAPES: Final = pytest.mark.parametrize(
    "later_turn",
    [
        json.dumps({"type": "response.create", "input": _INPUT_PAST_THE_ITPM_HEADROOM}),
        json.dumps({"type": "response.create", "response": {"input": _INPUT_PAST_THE_ITPM_HEADROOM}}),
    ],
    ids=["flat", "nested"],
)


def _itpm_used_on(usage: RouterUsageStore, minutes: tuple[str, ...]) -> None:
    for minute in minutes:
        usage.increment_local(
            CounterIncrement(
                UsageCounter("global_router", "ws-dep", "openai/gpt-5-mini", minute, "itpm"), _ITPM_350_USED, 60
            )
        )


async def _http_itpm_refusal(usage: RouterUsageStore, request_input: str) -> str:
    from litellm.exceptions import RateLimitError
    from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import (
        async_io_token_pre_call_check,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped deployment dict
        set_io_token_rate_limit_request_kwargs,
    )

    set_io_token_rate_limit_request_kwargs(
        {"input": request_input, "metadata": {}}, opens_responses_socket=False, metadata_channel="metadata"
    )
    with pytest.raises(RateLimitError) as refusal:
        await async_io_token_pre_call_check(usage, dict(_ITPM_350_DEPLOYMENT))
    return str(refusal.value)


class _HostCountingIn(PythonHost):
    def __init__(self, usage: RouterUsageStore) -> None:
        super().__init__()
        self._usage: Final = usage

    def router_usage(self, redis: RedisStores) -> RouterUsageStore:
        return self._usage


class _SilentProviderResponsesSocket(_ProviderResponsesSocket):
    """A provider's native Responses socket that takes every frame and never answers."""

    async def recv(self, decode: bool = False) -> str:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _BackendSending:
    """A provider socket that sends these events, then closes."""

    def __init__(self, *events: Mapping[str, object]) -> None:
        self.events: Final = list(events)

    async def recv(self, decode: bool = False) -> str:
        import websockets.exceptions

        if not self.events:
            raise websockets.exceptions.ConnectionClosed(None, None)
        return json.dumps(self.events.pop(0))


def _turn_logged_on_deployment(deployment_id: str) -> MagicMock:
    logging_obj: Final = MagicMock()
    logging_obj.litellm_params = {"litellm_metadata": {"model_info": {"id": deployment_id}}}
    logging_obj.copy_for_new_call.return_value = logging_obj
    logging_obj.dispatch_success_handlers = AsyncMock()
    logging_obj.dispatch_failure_handlers = AsyncMock()
    return logging_obj


def _logged_event_types(logging_obj: MagicMock) -> list[list[object]]:
    return [[event["type"] for event in call.args[0]] for call in logging_obj.dispatch_success_handlers.call_args_list]


class TestWebSocketTurnAdmission:
    """A turn after the connection's first is admitted by the deployment again before it reaches the provider."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("terminal_event", "counted_before_it_reaches_the_client"),
        [
            ({"type": "response.completed", "response": {"usage": _TURN_USAGE}}, [("ws-dep", 35)]),
            ({"type": "response.incomplete", "response": {"usage": _TURN_USAGE}}, [("ws-dep", 35)]),
            ({"type": "response.failed", "response": {"usage": _TURN_USAGE, "error": {"code": "server_error"}}}, []),
        ],
    )
    async def test_native_relay_counts_a_finished_turn_before_forwarding_its_terminal_event(
        self, terminal_event: dict[str, object], counted_before_it_reaches_the_client: list[tuple[object, int]]
    ):
        counted: Final[list[tuple[object, int]]] = []

        async def record_turn_usage(turn_litellm_params: Mapping[str, object], total_tokens: int) -> None:
            await asyncio.sleep(0)
            metadata: Final = turn_litellm_params["litellm_metadata"]
            assert isinstance(metadata, dict)
            counted.append((metadata["model_info"]["id"], total_tokens))

        class Client:
            def __init__(self) -> None:
                self.seen: Final[list[tuple[object, list[tuple[object, int]]]]] = []

            async def send_text(self, data: str) -> None:
                self.seen.append((json.loads(data)["type"], list(counted)))

        client: Final = Client()
        handler: Final = _make_streaming(
            websocket=client,
            backend_ws=_BackendSending({"type": "response.created", "response": {}}, terminal_event),
            logging_obj=_turn_logged_on_deployment("ws-dep"),
            turn_usage_recorder=record_turn_usage,
        )

        await handler.backend_to_client()

        assert client.seen == [
            ("response.created", []),
            (terminal_event["type"], counted_before_it_reaches_the_client),
        ]

    @pytest.mark.asyncio
    async def test_native_relay_forwards_and_logs_a_finished_turn_whose_usage_it_cannot_read(self):
        recorded: Final[list[int]] = []

        async def record_turn_usage(turn_litellm_params: Mapping[str, object], total_tokens: int) -> None:
            recorded.append(total_tokens)

        unreadable_usage: Final = {"input_tokens": None, "output_tokens": 3, "total_tokens": 3}
        client: Final = _ClientSocket()
        logging_obj: Final = _turn_logged_on_deployment("ws-dep")
        handler: Final = _make_streaming(
            websocket=client,
            backend_ws=_BackendSending(
                {"type": "response.created", "response": {}},
                {"type": "response.completed", "response": {"usage": unreadable_usage}},
            ),
            logging_obj=logging_obj,
            turn_usage_recorder=record_turn_usage,
        )

        await handler.backend_to_client()

        assert [event["type"] for event in client.sent] == ["response.created", "response.completed"]
        assert _logged_event_types(logging_obj) == [["response.created", "response.completed"]]
        assert recorded == []

    @pytest.mark.asyncio
    async def test_native_relay_finishes_counting_a_turn_before_logging_it_when_the_client_leaves(self):
        counting: Final = asyncio.Event()
        count_written: Final = asyncio.Event()
        counted: Final[list[int]] = []

        async def record_turn_usage_slowly(turn_litellm_params: Mapping[str, object], total_tokens: int) -> None:
            counting.set()
            await count_written.wait()
            counted.append(total_tokens)

        logging_obj: Final = _turn_logged_on_deployment("ws-dep")
        handler: Final = _make_streaming(
            websocket=_ClientSocket(),
            backend_ws=_BackendSending(
                {"type": "response.created", "response": {}},
                {"type": "response.completed", "response": {"usage": _TURN_USAGE}},
            ),
            logging_obj=logging_obj,
            turn_usage_recorder=record_turn_usage_slowly,
        )
        relay: Final = asyncio.create_task(handler.backend_to_client())
        await asyncio.wait_for(counting.wait(), timeout=5)

        relay.cancel()
        _ = await asyncio.wait((relay,), timeout=0.1)
        logged_while_counting: Final = _logged_event_types(logging_obj)
        count_written.set()
        with pytest.raises(asyncio.CancelledError):
            await relay

        assert logged_while_counting == []
        assert counted == [35]
        assert _logged_event_types(logging_obj) == [["response.created", "response.completed"]]

    @pytest.mark.asyncio
    async def test_native_relay_drops_a_later_turn_the_deployment_refuses(self):
        from unittest.mock import AsyncMock

        first, second, third = _turn_frames()
        cancel: Final = json.dumps({"type": "response.cancel"})
        turn_admission: Final = _admission_refusing_the_next_turn()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=[second, cancel, third, Exception("stop")])
        handler: Final = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            turn_admission=turn_admission,
        )

        await handler.client_to_backend()

        assert [json.loads(call.args[0]) for call in backend_ws.send.await_args_list] == [
            json.loads(first),
            json.loads(cancel),
            json.loads(third),
        ]
        assert turn_admission.await_count == 2
        refusal: Final = json.loads(websocket.send_text.await_args.args[0])
        assert refusal["status"] == 429
        assert refusal["error"]["type"] == "rate_limit_exceeded"
        assert "crossed budget" in refusal["error"]["message"]

    @pytest.mark.asyncio
    async def test_native_relay_reports_a_refused_turn_as_the_socket_failure(self):
        from unittest.mock import AsyncMock

        from litellm.exceptions import RateLimitError

        first, second, _ = _turn_frames()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.close = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=Exception("stop"))
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=[second, Exception("client gone")])
        handler: Final = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            turn_admission=_admission_refusing_the_next_turn(),
        )

        failure: Final = await handler.bidirectional_forward()

        assert isinstance(failure, RateLimitError)
        assert "crossed budget" in str(failure)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("upstream_events", "left_unfinished"),
        [
            pytest.param((), True, id="cut_before_any_event"),
            pytest.param((json.dumps({"type": "response.created", "response": {"id": "resp_turn"}}),), True, id="cut"),
            pytest.param((_turn_completed(),), False, id="completed"),
            pytest.param((_UPSTREAM_ERROR,), False, id="failed"),
        ],
    )
    async def test_native_relay_reports_a_turn_the_socket_closed_on_before_its_terminal_event(
        self, upstream_events: tuple[str, ...], left_unfinished: bool
    ) -> None:
        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        from litellm.caching.dual_cache import DualCache
        from litellm.responses.streaming_iterator import drain_logging_tasks
        from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck

        first, _, _ = _turn_frames()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=[*upstream_events, Exception("client left")])
        unfinished_reports: Final[list[str]] = []
        handler: Final = _make_streaming(
            websocket=_ClientSocket(),
            backend_ws=backend_ws,
            request_data={},
            logging_obj=_connection_logged_through(ModelRateLimitingCheck(DualCache()), {}),
            first_message=first,
            on_unfinished_turn=lambda: unfinished_reports.append("unfinished"),
        )

        await handler.client_to_backend()
        await handler.backend_to_client()
        await drain_logging_tasks()

        assert unfinished_reports == (["unfinished"] if left_unfinished else [])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("upstream_events", "tokens_held"),
        [
            pytest.param((), 500, id="cut_before_any_event"),
            pytest.param((_TURN_CREATED,), 500, id="cut_after_response_created"),
            pytest.param((_turn_completed(150, 50),), 200, id="completed"),
        ],
    )
    async def test_native_turn_logged_at_the_close_keeps_its_tpm_reservation_unless_it_reached_its_terminal_event(
        self, upstream_events: tuple[str, ...], tokens_held: int
    ) -> None:
        import websockets.exceptions  # noqa: F401  # backend_to_client reads this lazy submodule

        from litellm.caching.dual_cache import DualCache
        from litellm.litellm_core_utils.socket_logging import collect_socket_logging
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.hooks.parallel_request_limiter_v3 import (
            PROXY_MaxParallelRequestsHandler_v3,
            get_or_create_request_stash,
        )
        from litellm.proxy.utils import InternalUsageCache
        from litellm.redis.stores.rate_limits import RateLimitScope
        from litellm.responses.streaming_iterator import ResponsesWsTokenLimits, drain_logging_tasks

        limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(DualCache()))
        get_or_create_request_stash().owner_litellm_call_id = "connection-call"
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=[*upstream_events, Exception("client left")])
        handler: Final = _make_streaming(
            websocket=_ClientSocket(),
            backend_ws=backend_ws,
            request_data={},
            logging_obj=_connection_logged_through(limiter, {"user_api_key_hash": _TPM_KEY}),
            first_message=json.dumps(_FIVE_HUNDRED_TOKEN_FRAME),
            token_limits=ResponsesWsTokenLimits((limiter,), UserAPIKeyAuth(api_key=_TPM_KEY, tpm_limit=1000), "gpt-4o"),
        )

        with collect_socket_logging() as socket_logging:
            await handler.client_to_backend()
            await handler.backend_to_client()
            await drain_logging_tasks()
            await socket_logging.give_back_unclaimed()

        assert limiter.rate_limits.local((RateLimitScope("api_key", _TPM_KEY).counter("tokens"),))[0] == tokens_held

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("client_leaves_after", "left_unfinished"),
        [
            pytest.param(1, True, id="client_left_mid_turn"),
            pytest.param(None, False, id="client_read_the_whole_turn"),
        ],
    )
    async def test_managed_relay_reports_a_turn_its_client_left_before_the_terminal_event(
        self, client_leaves_after: int | None, left_unfinished: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        async def turn_stream():
            yield {"type": "response.created", "response": {"id": "resp_turn"}}
            yield {"type": "response.output_text.delta", "delta": "hel"}
            yield json.loads(_turn_completed())

        sends: Final[list[str]] = []

        async def send_text(data: str) -> None:
            if client_leaves_after is not None and len(sends) >= client_leaves_after:
                raise RuntimeError("WebSocket is not connected")
            sends.append(data)

        monkeypatch.setattr(litellm, "aresponses", AsyncMock(side_effect=lambda **kwargs: turn_stream()))
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock(side_effect=send_text)
        unfinished_reports: Final[list[str]] = []
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-4-5",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="connection-call",
                function_id="connection-call",
            ),
            on_unfinished_turn=lambda: unfinished_reports.append("unfinished"),
        )

        await handler._process_response_create(json.dumps({"type": "response.create", "input": "hi"}))

        assert unfinished_reports == (["unfinished"] if left_unfinished else [])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("events_before_cancel", "left_unfinished"),
        [
            pytest.param(1, True, id="cancelled_mid_turn"),
            pytest.param(3, False, id="cancelled_after_the_terminal_event"),
        ],
    )
    async def test_managed_relay_reports_a_turn_the_session_limit_cancelled_before_its_terminal_event(
        self, events_before_cancel: int, left_unfinished: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        events: Final = (
            {"type": "response.created", "response": {"id": "resp_turn"}},
            {"type": "response.output_text.delta", "delta": "hel"},
            json.loads(_turn_completed()),
        )

        async def turn_stream():
            for event in events[:events_before_cancel]:
                yield event
            await asyncio.Event().wait()

        sends: Final[list[str]] = []
        sent_every_event: Final = asyncio.Event()

        async def send_text(data: str) -> None:
            sends.append(data)
            if len(sends) == events_before_cancel:
                sent_every_event.set()

        monkeypatch.setattr(litellm, "aresponses", AsyncMock(side_effect=lambda **kwargs: turn_stream()))
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock(side_effect=send_text)
        unfinished_reports: Final[list[str]] = []
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-4-5",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="connection-call",
                function_id="connection-call",
            ),
            on_unfinished_turn=lambda: unfinished_reports.append("unfinished"),
        )
        turn: Final = asyncio.ensure_future(
            handler._process_response_create(json.dumps({"type": "response.create", "input": "hi"}))
        )
        await asyncio.wait_for(sent_every_event.wait(), timeout=5)

        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn

        assert unfinished_reports == (["unfinished"] if left_unfinished else [])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cut", ["client_left", "session_limit", "session_limit_then_shutdown"])
    async def test_managed_turn_cut_before_its_terminal_event_is_billed_for_what_the_provider_streamed(
        self, cut: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler, drain_logging_tasks

        def sse(event: Mapping[str, object]) -> bytes:
            return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

        def text_delta(text: str) -> bytes:
            return sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})

        provider_stream_closed: Final = asyncio.Event()

        class ProviderStillGenerating(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                async for frame in provider_frames():
                    yield frame

            async def aclose(self) -> None:
                provider_stream_closed.set()

        async def provider_frames() -> AsyncIterator[bytes]:
            yield sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_cut_turn",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-6",
                        "content": [],
                        "usage": {"input_tokens": 21, "output_tokens": 1},
                    },
                }
            )
            yield sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
            for text in ("The printing ", "press changed ", "how ideas ", "moved."):
                yield text_delta(text)
            await asyncio.Event().wait()

        respx_mock.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=ProviderStillGenerating()
            )
        )

        class SpendRows(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.rows: list[Mapping[str, object]] = []

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                await asyncio.sleep(0.2)
                self.rows.append(kwargs["standard_logging_object"])

        spend_rows: Final = SpendRows()
        monkeypatch.setattr(litellm, "callbacks", [spend_rows])
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        deltas_sent: Final[list[str]] = []
        delta_sent: Final = asyncio.Event()

        async def send_text(data: str) -> None:
            if cut == "client_left" and deltas_sent:
                raise RuntimeError("WebSocket is not connected")
            if json.loads(data)["type"] == "response.output_text.delta":
                deltas_sent.append(data)
                delta_sent.set()

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock(side_effect=send_text)
        unfinished_reports: Final[list[str]] = []
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-5-6",
            api_key="mock_api_key",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-5-6",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="connection-call",
                function_id="connection-call",
            ),
            on_unfinished_turn=lambda: unfinished_reports.append("unfinished"),
        )
        turn: Final = asyncio.ensure_future(
            handler._process_response_create(
                json.dumps({"type": "response.create", "input": "Tell me about the printing press."})
            )
        )
        await asyncio.wait_for(delta_sent.wait(), timeout=10)
        if cut == "client_left":
            await asyncio.wait_for(turn, timeout=10)
        else:
            turn.cancel()
            if cut == "session_limit_then_shutdown":
                await asyncio.sleep(0.05)
                turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
        rows_when_the_turn_ended: Final = len(spend_rows.rows)
        await drain_logging_tasks()

        assert rows_when_the_turn_ended == 1
        assert len(spend_rows.rows) == 1
        row: Final = spend_rows.rows[0]
        assert row["prompt_tokens"] == 21
        assert row["completion_tokens"] > 0
        assert row["response_cost"] > 0
        assert unfinished_reports == []
        assert provider_stream_closed.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("cut", "deltas_before_cut", "billed"),
        [
            pytest.param("client_left", 0, False, id="client_left_before_any_output"),
            pytest.param("session_limit", 2, True, id="session_limit_while_the_provider_close_fails"),
        ],
    )
    async def test_managed_turn_cut_on_a_native_responses_stream_bills_only_relayed_output(
        self,
        cut: str,
        deltas_before_cut: int,
        billed: bool,
        respx_mock: respx.MockRouter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler, drain_logging_tasks

        def sse(event: Mapping[str, object]) -> bytes:
            return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

        created: Final = {
            "id": "resp_cut_turn",
            "object": "response",
            "created_at": 1734366691,
            "status": "in_progress",
            "model": "grok-4.7",
            "output": [],
            "parallel_tool_calls": True,
            "usage": None,
        }

        class ProviderStillGenerating(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield sse({"type": "response.created", "response": created})
                for text in ("The printing ", "press changed ", "how ideas moved."):
                    yield sse(
                        {
                            "type": "response.output_text.delta",
                            "item_id": "msg_cut_turn",
                            "output_index": 0,
                            "content_index": 0,
                            "delta": text,
                        }
                    )
                await asyncio.Event().wait()

            async def aclose(self) -> None:
                raise httpx.ReadError("connection reset while closing")

        respx_mock.post("https://api.x.ai/v1/responses").mock(
            return_value=httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=ProviderStillGenerating()
            )
        )

        class SpendRows(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.rows: list[Mapping[str, object]] = []

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.rows.append(kwargs["standard_logging_object"])

        spend_rows: Final = SpendRows()
        monkeypatch.setattr(litellm, "callbacks", [spend_rows])
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        deltas_sent: Final[list[str]] = []
        ready_to_cut: Final = asyncio.Event()

        async def send_text(data: str) -> None:
            if cut == "client_left":
                ready_to_cut.set()
                raise RuntimeError("WebSocket is not connected")
            if json.loads(data)["type"] == "response.output_text.delta":
                deltas_sent.append(data)
                if len(deltas_sent) >= deltas_before_cut:
                    ready_to_cut.set()

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock(side_effect=send_text)
        unfinished_reports: Final[list[str]] = []
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="xai/grok-4.7",
            api_key="mock_api_key",
            logging_obj=Logging(
                model="xai/grok-4.7",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="connection-call",
                function_id="connection-call",
            ),
            on_unfinished_turn=lambda: unfinished_reports.append("unfinished"),
        )
        turn: Final = asyncio.ensure_future(
            handler._process_response_create(
                json.dumps({"type": "response.create", "input": "Tell me about the printing press."})
            )
        )
        await asyncio.wait_for(ready_to_cut.wait(), timeout=10)
        if cut == "client_left":
            await asyncio.wait_for(turn, timeout=10)
        else:
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
        await drain_logging_tasks()

        assert len(spend_rows.rows) == (1 if billed else 0)
        assert unfinished_reports == ([] if billed else ["unfinished"])
        if billed:
            assert spend_rows.rows[0]["completion_tokens"] > 0

    @pytest.mark.asyncio
    async def test_managed_turn_the_session_limit_cancels_before_the_provider_answers_stays_unfinished(
        self, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler, drain_logging_tasks

        provider_called: Final = asyncio.Event()

        async def provider_never_answers(request: httpx.Request) -> httpx.Response:
            provider_called.set()
            await asyncio.Event().wait()
            return httpx.Response(500)

        respx_mock.post("https://api.anthropic.com/v1/messages").mock(side_effect=provider_never_answers)

        class SpendRows(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.rows: list[Mapping[str, object]] = []

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.rows.append(kwargs["standard_logging_object"])

        spend_rows: Final = SpendRows()
        monkeypatch.setattr(litellm, "callbacks", [spend_rows])
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        unfinished_reports: Final[list[str]] = []
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="anthropic/claude-sonnet-5-6",
            api_key="mock_api_key",
            logging_obj=Logging(
                model="anthropic/claude-sonnet-5-6",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="connection-call",
                function_id="connection-call",
            ),
            on_unfinished_turn=lambda: unfinished_reports.append("unfinished"),
        )
        turn: Final = asyncio.ensure_future(
            handler._process_response_create(
                json.dumps({"type": "response.create", "input": "Tell me about the printing press."})
            )
        )
        await asyncio.wait_for(provider_called.wait(), timeout=10)

        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        await drain_logging_tasks()

        assert unfinished_reports == ["unfinished"]
        assert spend_rows.rows == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("first_turn_end", "first_turn_tokens"),
        [
            pytest.param(_turn_completed(), _OUTPUT_TOKENS_PER_TURN, id="first_turn_completed"),
            pytest.param(_UPSTREAM_ERROR, 0, id="first_turn_failed"),
        ],
    )
    async def test_native_relay_counts_every_turn_on_the_minute_it_finishes(
        self, first_turn_end: str, first_turn_tokens: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        from litellm.responses.streaming_iterator import drain_logging_tasks

        _turns_finish_at(monkeypatch, _TURNED_AT)
        usage: Final = _memory_usage()
        opened_with: Final = await _socket_opened_on(usage)
        first, second, third = _turn_frames()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.recv = AsyncMock(
            side_effect=[first_turn_end, _turn_completed(), _turn_completed(), Exception("stop")]
        )
        handler: Final = _make_streaming(
            websocket=_ClientSocket(second, third),
            backend_ws=backend_ws,
            request_data={},
            logging_obj=_connection_logged_through(_rate_limit_check(usage), opened_with),
            first_message=first,
            turn_admission=_later_turns_admitted_through(usage),
        )

        await handler.client_to_backend()
        await handler.backend_to_client()
        await drain_logging_tasks()

        assert usage.get_local(_OPENED_ON) == _OTHER_USAGE
        assert usage.get_local(_TURNED_ON) == _OTHER_USAGE + first_turn_tokens + 2 * _OUTPUT_TOKENS_PER_TURN

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("cached_tokens", "counted_input_tokens"),
        [
            pytest.param(800, _TURN_INPUT_TOKENS - 800, id="cached_input"),
            pytest.param(0, _TURN_INPUT_TOKENS, id="uncached_input"),
        ],
    )
    async def test_native_relay_leaves_a_turn_s_cached_input_out_of_the_deployment_s_itpm(
        self, cached_tokens: int, counted_input_tokens: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        from litellm.responses.streaming_iterator import drain_logging_tasks
        from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import async_admit_io_token_turn

        _turns_finish_at(monkeypatch, _OPENED_AT)
        usage: Final = _memory_usage()
        opened_with: Final = await async_admit_io_token_turn(usage, _ITPM_DEPLOYMENT, _OPENED_AT, {"input": "one"})
        first, _, _ = _turn_frames()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=[_turn_completed_reading_cache(cached_tokens), Exception("stop")])
        handler: Final = _make_streaming(
            websocket=_ClientSocket(),
            backend_ws=backend_ws,
            request_data={},
            logging_obj=_connection_logged_through(_rate_limit_check(usage), opened_with),
            first_message=first,
        )

        await handler.client_to_backend()
        await handler.backend_to_client()
        await drain_logging_tasks()

        assert usage.get_local(_ITPM_OPENED_ON) == counted_input_tokens

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failing_turns", "first_turn_tokens"),
        [
            pytest.param(frozenset(), _OUTPUT_TOKENS_PER_TURN, id="first_turn_completed"),
            pytest.param(frozenset({1}), 0, id="first_turn_failed"),
        ],
    )
    async def test_managed_relay_counts_every_turn_on_the_minute_it_finishes(
        self, monkeypatch: pytest.MonkeyPatch, failing_turns: frozenset[int], first_turn_tokens: int
    ) -> None:

        _turns_finish_at(monkeypatch, _TURNED_AT)
        usage: Final = _memory_usage()
        opened_with: Final = await _socket_opened_on(usage)

        await _run_managed_relay(
            monkeypatch,
            _TwoOutputTokenTurns(failing_turns),
            _rate_limit_check(usage),
            _turn_frames(),
            _later_turns_admitted_through(usage),
            opened_with,
        )

        assert usage.get_local(_OPENED_ON) == _OTHER_USAGE
        assert usage.get_local(_TURNED_ON) == _OTHER_USAGE + first_turn_tokens + 2 * _OUTPUT_TOKENS_PER_TURN

    @pytest.mark.asyncio
    async def test_managed_relay_sends_the_provider_only_the_metadata_each_turn_carries(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        _turns_finish_at(monkeypatch, _TURNED_AT)
        provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=_provider_turn_stream)
        client_metadata: Final = {"session": "abc", "team": "search"}
        usage: Final = _memory_usage()

        await _relay_turns_to(
            monkeypatch,
            "openai/gpt-5-mini",
            _rate_limit_check(usage),
            tuple(
                json.dumps({"type": "response.create", "input": word, "metadata": client_metadata})
                for word in ("one", "two")
            ),
            _later_turns_admitted_through(usage),
            await _socket_opened_on(usage),
            api_key="sk-fake",
        )

        assert [json.loads(call.request.read()).get("metadata") for call in provider.calls] == [
            client_metadata,
            client_metadata,
        ]
        assert usage.get_local(_TURNED_ON) == _OTHER_USAGE + 2 * _OUTPUT_TOKENS_PER_TURN

    @pytest.mark.asyncio
    async def test_native_relay_sends_the_provider_only_the_metadata_the_socket_opened_with(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import patch

        from litellm import Router

        monkeypatch.setenv("LITELLM_RUST", "false")
        provider: Final = _ProviderResponsesSocket()
        client_metadata: Final = {"session": "abc", "team": "search"}
        first, second, _ = _turn_frames()
        router: Final = Router(
            model_list=[
                {
                    "model_name": "ws-io",
                    "litellm_params": {
                        "model": "openai/gpt-5-mini",
                        "api_key": "sk-fake",
                        "itpm": 40_000,
                        "otpm": 4096,
                    },
                    "model_info": {"id": "ws-dep"},
                }
            ],
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )

        with patch("websockets.connect", provider.connect):
            await router._aresponses_websocket(
                model="ws-io",
                websocket=_ClientSocket(second),
                first_message=first,
                metadata=dict(client_metadata),
            )

        assert [frame.get("metadata") for frame in provider.sent] == [client_metadata, client_metadata]

    @pytest.mark.asyncio
    async def test_native_relay_answers_a_later_turn_a_routing_callback_blocks_with_its_status_and_detail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import patch

        import litellm
        from litellm import Router

        monkeypatch.setenv("LITELLM_RUST", "false")
        monkeypatch.setattr(litellm, "callbacks", [_RoutingCheckBlockingEveryLaterTurn()])
        provider: Final = _ProviderResponsesSocket()
        first, second, _ = _turn_frames()
        client: Final = _ClientSocket(second)
        router: Final = Router(
            model_list=[
                {
                    "model_name": "ws-model",
                    "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "<API_KEY>"},
                    "model_info": {"id": "ws-dep"},
                }
            ]
        )

        with patch("websockets.connect", provider.connect):
            await router._aresponses_websocket(model="ws-model", websocket=client, first_message=first)

        assert _errors(client) == [(403, {"type": "invalid_request_error", "message": "blocked"})]
        assert [frame.get("input") for frame in provider.sent] == ["one"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider_model", ["openai/gpt-6.3-astra", "anthropic/claude-sonnet-5-5"])
    async def test_routed_relay_checks_frames_against_the_project_cap_of_its_model_group(
        self, monkeypatch: pytest.MonkeyPatch, provider_model: str
    ) -> None:
        from unittest.mock import patch

        provider: Final = _ProviderResponsesSocket()
        client: Final = _ClientSocket()

        with patch("websockets.connect", provider.connect):
            await _routed_project_session(
                monkeypatch,
                provider_model,
                {"model_itpm_limit": {"codex-model": 100}},
                client,
                json.dumps({"type": "response.create", "input": "long " * 400}),
            )

        assert provider.sent == []
        assert [(status, error["type"]) for status, error in _errors(client)] == [(429, "rate_limit_exceeded")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("relay", ["native", "managed"])
    @pytest.mark.parametrize(
        ("project_metadata", "answered_turns"),
        [
            ({"model_otpm_limit": {"codex-model": 1500}}, 4),
            ({"model_itpm_limit": {"codex-model": 12}}, 3),
        ],
        ids=["output-hold-given-back", "reported-input-charged"],
    )
    async def test_relay_settles_each_turns_project_hold_to_the_usage_the_provider_reports(
        self,
        monkeypatch: pytest.MonkeyPatch,
        relay: str,
        project_metadata: Mapping[str, Mapping[str, int]],
        answered_turns: int,
    ) -> None:
        later_turn: Final = json.dumps({"type": "response.create", "input": "two"})
        client: Final = _ClientChainingOnEachReply(*(lambda _answer: later_turn,) * 3)

        await _project_session(
            monkeypatch, relay, project_metadata, client, json.dumps({"type": "response.create", "input": "one"})
        )

        assert [frame["type"] for frame in client.sent].count("response.completed") == answered_turns
        assert [(status, error["type"]) for status, error in _errors(client)] == [(429, "rate_limit_exceeded")] * (
            4 - answered_turns
        )

    @staticmethod
    def _backend_event(kind: str, response_id: str | None, tokens: int = 0, stream_id: str | None = None) -> str:
        usage: Final = {"input_tokens": tokens, "output_tokens": tokens, "total_tokens": 2 * tokens}
        return json.dumps(
            {
                "type": kind,
                "response": {"output": [], "usage": usage} | ({} if response_id is None else {"id": response_id}),
            }
            | ({} if stream_id is None else {"stream_id": stream_id})
        )

    @staticmethod
    async def _settled_turns(client_frames_and_backend_events: Sequence[tuple[str, str]]) -> list[tuple[str, int, int]]:
        """Replay ``("client", turn name or non-turn frame type)`` and ``("backend", event)`` steps in order and
        return each quota settlement as ``(turn name, input tokens, output tokens)``. A turn name ending in
        ``@lane`` is sent with that ``stream_id``, which is empty for a name ending in ``@``."""
        settled: Final[list[tuple[str, int, int]]] = []

        def settlement(turn: str):
            async def settle(input_tokens: int, output_tokens: int) -> None:
                settled.append((turn, input_tokens, output_tokens))

            return settle

        connection_logging: Final = MagicMock()
        turn_logging: Final = connection_logging.copy_for_new_call.return_value
        turn_logging.dispatch_success_handlers = AsyncMock()
        turn_logging.dispatch_failure_handlers = AsyncMock()
        handler: Final = _make_streaming(
            websocket=MagicMock(), backend_ws=MagicMock(), logging_obj=connection_logging, request_data={}
        )
        for side, value in client_frames_and_backend_events:
            if side == "backend":
                await handler._record_backend_event(value)
            elif value.startswith("turn:"):
                _, on_a_lane, stream_id = value.partition("@")
                handler._record_client_frame(
                    json.dumps(
                        {"type": "response.create", "input": value} | ({"stream_id": stream_id} if on_a_lane else {})
                    ),
                    quota_settlements=(settlement(value),),
                )
            else:
                handler._record_client_frame(json.dumps({"type": value}))
        return settled

    _SOCKET_ERROR: Final = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}})

    @pytest.mark.asyncio
    async def test_a_socket_error_or_another_turns_completion_never_settles_a_running_turn(self) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:large"),
                ("backend", self._backend_event("response.created", "resp_large")),
                ("client", "not.a.turn"),
                ("client", "turn:small"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_small")),
                ("backend", self._backend_event("response.completed", "resp_small", 1)),
                ("backend", self._backend_event("response.completed", "resp_large", 90)),
            )
        )

        assert settled == [("turn:small", 1, 1), ("turn:large", 90, 90)]

    @pytest.mark.asyncio
    async def test_an_error_during_a_running_turn_is_still_logged_as_a_failure_after_the_turn_completes(self) -> None:
        connection_logging: Final = MagicMock()
        turn_logging: Final = connection_logging.copy_for_new_call.return_value
        turn_logging.dispatch_success_handlers = AsyncMock()
        turn_logging.dispatch_failure_handlers = AsyncMock()
        handler: Final = _make_streaming(
            websocket=MagicMock(), backend_ws=MagicMock(), logging_obj=connection_logging, request_data={}
        )
        handler._record_client_frame(json.dumps({"type": "response.create", "input": "hi"}))

        for event in (
            self._backend_event("response.created", "resp_running"),
            self._SOCKET_ERROR,
            self._backend_event("response.completed", "resp_running", 5),
        ):
            await handler._record_backend_event(event)
        await asyncio.sleep(0)

        assert turn_logging.dispatch_failure_handlers.call_count == 1
        assert turn_logging.dispatch_success_handlers.call_count == 1

    @pytest.mark.asyncio
    async def test_the_error_for_a_frame_that_is_not_a_turn_never_settles_the_turn_sent_after_it(self) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:first"),
                ("backend", self._backend_event("response.created", "resp_first")),
                ("backend", self._backend_event("response.completed", "resp_first", 2)),
                ("client", "not.a.turn"),
                ("client", "turn:large"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_large")),
                ("backend", self._backend_event("response.completed", "resp_large", 90)),
            )
        )

        assert settled == [("turn:first", 2, 2), ("turn:large", 90, 90)]

    @pytest.mark.asyncio
    async def test_a_turn_rejected_while_another_runs_keeps_its_estimate_and_the_next_turn_settles_on_its_own_usage(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:running"),
                ("backend", self._backend_event("response.created", "resp_running")),
                ("client", "turn:rejected"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.completed", "resp_running", 5)),
                ("client", "turn:later"),
                ("backend", self._backend_event("response.created", "resp_later")),
                ("backend", self._backend_event("response.completed", "resp_later", 7)),
            )
        )

        assert settled == [("turn:running", 5, 5), ("turn:later", 7, 7)]

    @pytest.mark.asyncio
    async def test_a_turn_rejected_after_the_client_sent_a_buffer_frame_keeps_its_estimate(self) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "content_part_buffer.create"),
                ("backend", json.dumps({"type": "content_part_buffer.created", "buffer_id": "buf_1"})),
                ("client", "turn:invalid"),
                ("backend", self._SOCKET_ERROR),
                ("client", "turn:valid"),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 7)),
            )
        )

        assert settled == [("turn:valid", 7, 7)]

    @pytest.mark.asyncio
    async def test_a_turn_rejected_after_the_error_for_an_earlier_frame_that_is_not_a_turn_gives_its_estimate_back(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "response.cancel"),
                ("backend", self._SOCKET_ERROR),
                ("client", "turn:invalid"),
                ("backend", self._SOCKET_ERROR),
                ("client", "turn:valid"),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 7)),
            )
        )

        assert settled == [("turn:invalid", 0, 0), ("turn:valid", 7, 7)]

    async def _settled_after_other_frames_each_answered_by_an_error(
        self, other_frames: int
    ) -> list[tuple[str, int, int]]:
        return await self._settled_turns(
            (
                *((("client", "response.cancel"),) * other_frames),
                *((("backend", self._SOCKET_ERROR),) * other_frames),
                ("client", "turn:invalid"),
                ("backend", self._SOCKET_ERROR),
                ("client", "turn:valid"),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 7)),
            )
        )

    @pytest.mark.asyncio
    async def test_a_rejected_turn_gives_its_estimate_back_after_as_many_other_frames_as_are_remembered(self) -> None:
        from litellm.responses.streaming_iterator import _MAX_OTHER_WS_FRAMES_UNANSWERED

        settled: Final = await self._settled_after_other_frames_each_answered_by_an_error(
            _MAX_OTHER_WS_FRAMES_UNANSWERED - 1
        )

        assert settled == [("turn:invalid", 0, 0), ("turn:valid", 7, 7)]

    @pytest.mark.asyncio
    async def test_a_rejected_turn_keeps_its_estimate_after_more_other_frames_than_are_remembered(self) -> None:
        from litellm.responses.streaming_iterator import _MAX_OTHER_WS_FRAMES_UNANSWERED

        settled: Final = await self._settled_after_other_frames_each_answered_by_an_error(
            _MAX_OTHER_WS_FRAMES_UNANSWERED + 1
        )

        assert settled == [("turn:valid", 7, 7)]

    @pytest.mark.asyncio
    async def test_an_error_on_another_lane_leaves_a_frame_that_is_not_a_turn_still_unanswered(self) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "input_audio_buffer.append"),
                ("backend", json.dumps(json.loads(self._SOCKET_ERROR) | {"stream_id": "a"})),
                ("client", "turn:valid"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 7)),
            )
        )

        assert settled == [("turn:valid", 7, 7)]

    @pytest.mark.asyncio
    async def test_an_error_during_a_turn_running_on_an_unechoed_stream_lane_never_settles_a_queued_turn(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:running@a"),
                ("backend", self._backend_event("response.created", "resp_running")),
                ("client", "turn:queued"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.completed", "resp_running", 5)),
                ("backend", self._backend_event("response.created", "resp_queued")),
                ("backend", self._backend_event("response.completed", "resp_queued", 9)),
            )
        )

        assert settled == [("turn:running@a", 5, 5), ("turn:queued", 9, 9)]

    @pytest.mark.asyncio
    async def test_turns_on_a_stream_lane_settle_to_their_usage_when_the_provider_never_echoes_the_stream_id(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:first@a"),
                ("backend", self._backend_event("response.created", "resp_first")),
                ("backend", json.dumps({"type": "response.output_text.delta", "delta": "hi"})),
                ("backend", self._backend_event("response.completed", "resp_first", 3)),
                ("client", "turn:second@a"),
                ("backend", self._backend_event("response.created", "resp_second")),
                ("backend", self._backend_event("response.completed", "resp_second", 9)),
            )
        )

        assert settled == [("turn:first@a", 3, 3), ("turn:second@a", 9, 9)]

    @pytest.mark.asyncio
    async def test_a_queued_turn_still_takes_its_own_response_after_an_error_arrived_while_another_turn_ran(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:running"),
                ("backend", self._backend_event("response.created", "resp_running")),
                ("client", "turn:queued"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_queued")),
                ("backend", self._backend_event("response.completed", "resp_queued", 7)),
            )
        )

        assert settled == [("turn:queued", 7, 7)]

    @pytest.mark.asyncio
    async def test_an_error_on_one_stream_lane_never_settles_a_turn_on_another_lane(self) -> None:
        lane_c_error: Final = json.dumps(json.loads(self._SOCKET_ERROR) | {"stream_id": "c"})
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:large@a"),
                ("client", "turn:small@b"),
                ("client", "turn:invalid@c"),
                ("backend", lane_c_error),
                ("backend", self._backend_event("response.created", "resp_large", stream_id="a")),
                ("backend", self._backend_event("response.created", "resp_small", stream_id="b")),
                ("backend", self._backend_event("response.completed", "resp_small", 1, stream_id="b")),
                ("backend", self._backend_event("response.completed", "resp_large", 90, stream_id="a")),
            )
        )

        assert settled == [("turn:invalid@c", 0, 0), ("turn:small@b", 1, 1), ("turn:large@a", 90, 90)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "client_frames",
        [
            pytest.param(("turn:rejected-for-its-stream-id@", "turn:valid"), id="rejected-turn-sent-first"),
            pytest.param(("turn:valid", "turn:rejected-for-its-stream-id@"), id="rejected-turn-sent-second"),
        ],
    )
    async def test_an_error_rejecting_a_turn_for_its_stream_id_never_settles_a_turn_on_the_default_lane(
        self, client_frames: tuple[str, ...]
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                *(("client", frame) for frame in client_frames),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 90)),
            )
        )

        assert settled == [("turn:valid", 90, 90)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("client_frames", "settled_turns"),
        [
            pytest.param(("turn:large", "content_part_buffer.append"), [("turn:large", 90, 90)], id="one-turn"),
            pytest.param(
                ("turn:large", "content_part_buffer.append", "turn:small"),
                [("turn:large", 90, 90), ("turn:small", 5, 5)],
                id="a-second-turn-queued",
            ),
        ],
    )
    async def test_the_error_for_a_buffer_frame_that_arrives_before_the_turn_starts_never_settles_the_turn(
        self, client_frames: tuple[str, ...], settled_turns: list[tuple[str, int, int]]
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                *(("client", frame) for frame in client_frames),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_large")),
                ("backend", self._backend_event("response.completed", "resp_large", 90)),
                ("backend", self._backend_event("response.created", "resp_small")),
                ("backend", self._backend_event("response.completed", "resp_small", 5)),
            )
        )

        assert settled == settled_turns

    @pytest.mark.asyncio
    async def test_a_second_error_never_settles_a_turn_sent_while_an_earlier_error_was_still_unexplained(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "content_part_buffer.append"),
                ("client", "turn:rejected-for-its-stream-id@"),
                ("backend", self._SOCKET_ERROR),
                ("client", "turn:valid"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 90)),
            )
        )

        assert settled == [("turn:valid", 90, 90)]

    @pytest.mark.asyncio
    async def test_the_late_error_for_a_turn_held_during_a_running_turn_never_settles_the_turn_sent_after_it(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:long"),
                ("backend", self._backend_event("response.created", "resp_long")),
                ("client", "turn:rejected-for-its-stream-id@"),
                ("client", "content_part_buffer.append"),
                ("backend", self._SOCKET_ERROR),
                ("client", "turn:valid"),
                ("backend", self._backend_event("response.incomplete", "resp_long", 136)),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 12)),
            )
        )

        assert settled == [("turn:long", 136, 136), ("turn:valid", 12, 12)]

    @pytest.mark.asyncio
    async def test_an_invalid_turn_gives_its_estimate_back_while_a_turn_waits_on_a_lane_the_provider_answered_on(
        self,
    ) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:first@a"),
                ("backend", self._backend_event("response.created", "resp_first", stream_id="a")),
                ("backend", self._backend_event("response.completed", "resp_first", 3, stream_id="a")),
                ("client", "turn:second@a"),
                ("client", "turn:invalid"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_second", stream_id="a")),
                ("backend", self._backend_event("response.completed", "resp_second", 9, stream_id="a")),
            )
        )

        assert settled == [("turn:first@a", 3, 3), ("turn:invalid", 0, 0), ("turn:second@a", 9, 9)]

    @pytest.mark.asyncio
    async def test_a_response_event_with_no_id_goes_to_the_turn_and_not_to_a_frame_that_is_not_a_turn(self) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "not.a.turn"),
                ("client", "turn:only"),
                ("backend", self._backend_event("response.failed", None, 3)),
            )
        )

        assert settled == [("turn:only", 3, 3)]

    @pytest.mark.asyncio
    async def test_an_invalid_turn_rejected_between_turns_gives_its_estimate_back(self) -> None:
        settled: Final = await self._settled_turns(
            (
                ("client", "turn:invalid"),
                ("client", "turn:valid"),
                ("backend", self._SOCKET_ERROR),
                ("backend", self._backend_event("response.created", "resp_valid")),
                ("backend", self._backend_event("response.completed", "resp_valid", 7)),
            )
        )

        assert settled == [("turn:invalid", 0, 0), ("turn:valid", 7, 7)]

    @pytest.mark.asyncio
    async def test_native_relay_leaves_cached_input_out_of_a_turns_project_input_charge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import patch

        later_turn: Final = json.dumps({"type": "response.create", "input": "two"})
        client: Final = _ClientChainingOnEachReply(*(lambda _answer: later_turn,) * 3)
        provider: Final = _ProviderResponsesSocket(lambda: _turn_completed(input_tokens=5, cached_tokens=4))

        with patch("websockets.connect", provider.connect):
            await _routed_project_session(
                monkeypatch,
                "openai/gpt-6.3-astra",
                {"model_itpm_limit": {"codex-model": 12}},
                client,
                json.dumps({"type": "response.create", "input": "one"}),
            )

        assert [frame["type"] for frame in client.sent].count("response.completed") == 4
        assert _errors(client) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("relay", ["native", "managed"])
    async def test_relay_gives_back_the_project_hold_of_a_frame_a_guardrail_blocks(
        self, monkeypatch: pytest.MonkeyPatch, relay: str
    ) -> None:
        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame

        async def block_every_frame(_frame: str) -> GuardedResponsesWsFrame:
            raise ValueError("blocked by a guardrail")

        five_hundred_token_frame: Final = json.dumps({"type": "response.create", "input": "long " * 400})
        client: Final = _ClientChainingOnEachReply(lambda _answer: five_hundred_token_frame)

        await _project_session(
            monkeypatch,
            relay,
            {"model_itpm_limit": {"codex-model": 600}},
            client,
            five_hundred_token_frame,
            frame_guard=block_every_frame,
        )

        assert [status for status, _ in _errors(client)] == [400, 400]

    @pytest.mark.asyncio
    @_LATER_TURN_SHAPES
    async def test_native_relay_refuses_a_later_turn_whose_input_would_pass_the_itpm_limit_like_http(
        self, monkeypatch: pytest.MonkeyPatch, later_turn: str
    ) -> None:
        from datetime import timedelta
        from unittest.mock import patch

        from litellm import Router
        from litellm.router import router_arguments
        from litellm.router_config import build_router_config
        from litellm.utils import get_utc_datetime

        monkeypatch.setenv("LITELLM_RUST", "false")
        usage: Final = _memory_usage()
        router: Final = Router.from_config(
            build_router_config(
                router_arguments(
                    model_list=[
                        {
                            "model_name": "ws-io",
                            "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "sk-fake", "itpm": 350},
                            "model_info": {"id": "ws-dep"},
                        }
                    ],
                    optional_pre_call_checks=["enforce_model_rate_limits"],
                )
            ),
            _HostCountingIn(usage),
        )
        now: Final = get_utc_datetime()
        _itpm_used_on(usage, (now.strftime("%H-%M"), (now + timedelta(minutes=1)).strftime("%H-%M")))
        http_refusal: Final = await asyncio.create_task(_http_itpm_refusal(usage, _INPUT_PAST_THE_ITPM_HEADROOM))
        provider: Final = _SilentProviderResponsesSocket()
        client: Final = _ClientSocket(later_turn)
        first, _, _ = _turn_frames()

        with patch("websockets.connect", provider.connect):
            await router._aresponses_websocket(model="ws-io", websocket=client, first_message=first, input="one")

        assert _errors(client) == [(429, {"type": "rate_limit_exceeded", "message": http_refusal})]
        assert [frame.get("input") for frame in provider.sent] == ["one"]

    @pytest.mark.asyncio
    @_LATER_TURN_SHAPES
    async def test_managed_relay_refuses_a_later_turn_whose_input_would_pass_the_itpm_limit_like_http(
        self, monkeypatch: pytest.MonkeyPatch, later_turn: str
    ) -> None:
        from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import async_admit_io_token_turn

        _turns_finish_at(monkeypatch, _OPENED_AT)
        usage: Final = _memory_usage()
        _itpm_used_on(usage, ("12-34", "12-35"))
        http_refusal: Final = await asyncio.create_task(_http_itpm_refusal(usage, _INPUT_PAST_THE_ITPM_HEADROOM))
        first, _, _ = _turn_frames()

        websocket: Final = await _run_managed_relay(
            monkeypatch,
            _TwoOutputTokenTurns(),
            _rate_limit_check(usage),
            (first, later_turn),
            partial(async_admit_io_token_turn, usage, _ITPM_350_DEPLOYMENT, _TURNED_AT),
            await async_admit_io_token_turn(usage, _ITPM_350_DEPLOYMENT, _OPENED_AT, {"input": "one"}),
        )

        assert _errors(websocket) == [(429, {"type": "rate_limit_exceeded", "message": http_refusal})]
        assert [frame["type"] for frame in websocket.sent].count("response.completed") == 1

    @pytest.mark.asyncio
    async def test_managed_relay_skips_a_later_turn_the_deployment_refuses(self, monkeypatch: pytest.MonkeyPatch):
        from unittest.mock import AsyncMock

        import litellm
        from litellm.exceptions import RateLimitError
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        answered: Final[list[object]] = []

        async def fake_aresponses(*args: object, **kwargs: object):
            answered.append(kwargs.get("input"))

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        first, second, third = _turn_frames()
        turn_admission: Final = _admission_refusing_the_next_turn()
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=[second, third, Exception("stop")])
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            first_message=first,
            turn_admission=turn_admission,
        )

        failure: Final = await handler.run()

        assert len(answered) == 2
        assert "two" not in json.dumps(answered)
        assert turn_admission.await_count == 2
        assert isinstance(failure, RateLimitError)
        assert "crossed budget" in str(failure)
        refusals: Final = [
            json.loads(call.args[0])
            for call in websocket.send_text.await_args_list
            if json.loads(call.args[0]).get("type") == "error"
        ]
        assert [(refusal["status"], refusal["error"]["type"]) for refusal in refusals] == [(429, "rate_limit_exceeded")]

    @pytest.mark.asyncio
    @_TURN_REFUSALS
    async def test_managed_socket_checks_token_limits_before_every_turn_and_marks_each_turn(
        self, monkeypatch: pytest.MonkeyPatch, refusal: Exception, refusal_frame: tuple[int, str, str]
    ) -> None:
        import litellm
        from litellm.constants import RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY
        from litellm.litellm_core_utils.core_helpers import as_str_mapping
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
        from litellm.proxy._types import UserAPIKeyAuth

        answered: Final[list[tuple[str, object]]] = []

        async def fake_aresponses(*args: object, **kwargs: object):
            turn_metadata: Final = as_str_mapping(kwargs.get("litellm_metadata"))
            answered.append(
                (
                    json.dumps(kwargs.get("input")),
                    None if turn_metadata is None else turn_metadata.get(RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY),
                )
            )

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        token_limits: Final = _TokenLimits(None, refusal, None)
        monkeypatch.setattr(litellm, "callbacks", [token_limits])
        deployment_admission: Final = AsyncMock(return_value={})
        user_api_key_dict: Final = UserAPIKeyAuth(api_key="hashed-key", tpm_limit=1000)
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)

        await BaseLLMHTTPHandler().async_responses_websocket(
            model="anthropic/claude-sonnet-4-5",
            websocket=websocket,
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="socket-open",
                function_id="test-func",
            ),
            responses_api_provider_config=None,
            user_api_key_dict=user_api_key_dict,
            litellm_metadata={"model_group": "claude-ws"},
            first_message=first,
            turn_admission=deployment_admission,
        )

        assert [("two" in turn_input, "three" in turn_input) for turn_input, _ in answered] == [
            (False, False),
            (False, True),
        ]
        assert [socket_call_id for _, socket_call_id in answered] == ["socket-open", "socket-open"]
        assert token_limits.checked == [(user_api_key_dict, "claude-ws")] * 3
        assert deployment_admission.await_count == 1
        assert [(status, error["type"], error["message"]) for status, error in _errors(websocket)] == [refusal_frame]

    @pytest.mark.asyncio
    @_TURN_REFUSALS
    @pytest.mark.parametrize(
        "keyed, forwarded, refused",
        [(True, ["one", "three"], True), (False, ["one", "two", "three"], False)],
        ids=["keyed", "keyless"],
    )
    async def test_native_socket_checks_token_limits_before_every_turn_of_a_keyed_socket(
        self,
        monkeypatch: pytest.MonkeyPatch,
        keyed: bool,
        forwarded: list[str],
        refused: bool,
        refusal: Exception,
        refusal_frame: tuple[int, str, str],
    ) -> None:
        from unittest.mock import patch

        import litellm
        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
        from litellm.proxy._types import UserAPIKeyAuth

        token_limits: Final = _TokenLimits(None, refusal, None)
        monkeypatch.setattr(litellm, "callbacks", [token_limits])
        provider: Final = _ProviderResponsesSocket()
        config: Final = MagicMock(spec=OpenAIResponsesAPIConfig)
        config.supports_native_websocket.return_value = True
        config.model_in_websocket_url.return_value = True
        config.get_websocket_url.return_value = "wss://api.openai.com/v1/responses"
        config.validate_environment.return_value = {}
        logging_obj: Final = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        user_api_key_dict: Final = UserAPIKeyAuth(api_key="hashed-key", tpm_limit=1000) if keyed else None
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)

        with patch("websockets.connect", provider.connect):
            await BaseLLMHTTPHandler().async_responses_websocket(
                model="gpt-5.4",
                websocket=websocket,
                logging_obj=logging_obj,
                responses_api_provider_config=config,
                api_key="sk-test",
                user_api_key_dict=user_api_key_dict,
                first_message=first,
            )

        assert [frame["input"] for frame in provider.sent] == forwarded
        assert token_limits.checked == ([(user_api_key_dict, "gpt-5.4")] * 3 if keyed else [])
        assert [(status, error["type"], error["message"]) for status, error in _errors(websocket)] == (
            [refusal_frame] if refused else []
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "later_hook_refuses, expected_sent, expected_refunded",
        [
            (False, ["reservation-1", "reservation-3"], ["reservation-2"]),
            (True, ["reservation-1", "reservation-2"], ["reservation-3"]),
        ],
        ids=["deployment-refuses", "later-token-limit-refuses"],
    )
    async def test_managed_socket_carries_each_turns_tpm_reservation_and_gives_back_a_refused_turns(
        self,
        monkeypatch: pytest.MonkeyPatch,
        later_hook_refuses: bool,
        expected_sent: list[str | None],
        expected_refunded: list[str],
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.core_helpers import as_str_mapping
        from litellm.litellm_core_utils.internal_call_metadata import SOCKET_TURN_TPM_RESERVATION_ID_KEY
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
        from litellm.proxy._types import UserAPIKeyAuth

        reservations_sent: Final[list[object]] = []

        async def fake_aresponses(*args: object, **kwargs: object):
            turn_metadata: Final = as_str_mapping(kwargs.get("litellm_metadata")) or {}
            reservations_sent.append(turn_metadata.get(SOCKET_TURN_TPM_RESERVATION_ID_KEY))

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        reservations: Final = _TurnTokenReservations()
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [reservations, _TokenLimits(None, None, _out_of_tokens())] if later_hook_refuses else [reservations],
        )
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)

        await BaseLLMHTTPHandler().async_responses_websocket(
            model="anthropic/claude-sonnet-4-5",
            websocket=websocket,
            logging_obj=Logging(
                model="anthropic/claude-sonnet-4-5",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="socket-open",
                function_id="test-func",
            ),
            responses_api_provider_config=None,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", tpm_limit=1000),
            litellm_metadata={"model_group": "claude-ws"},
            first_message=first,
            turn_admission=None if later_hook_refuses else _admission_refusing_the_next_turn(),
        )

        assert reservations_sent == expected_sent
        assert reservations.refunded == expected_refunded
        assert [(status, error["type"]) for status, error in _errors(websocket)] == [(429, "rate_limit_exceeded")]

    @pytest.mark.asyncio
    async def test_native_socket_turn_logs_carry_the_tpm_reservation_its_admission_took(self) -> None:
        import websockets.exceptions  # noqa: F401  # backend_to_client reads this lazy submodule

        from litellm.litellm_core_utils.internal_call_metadata import SOCKET_TURN_TPM_RESERVATION_ID_KEY
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.responses.streaming_iterator import ResponsesWsTokenLimits
        from litellm.types.utils import CallTypes

        logged_reservations: Final[list[tuple[object, object]]] = []

        class RecordingLogging(Logging):
            def pre_call(
                self, input: object, api_key: object, model: object = None, additional_args: object = None
            ) -> None:
                return None

            async def dispatch_success_handlers(self, result: object = None, **kwargs: object) -> None:
                logged_reservations.append(
                    (
                        self.litellm_params["metadata"].get(SOCKET_TURN_TPM_RESERVATION_ID_KEY),
                        self.litellm_params["litellm_metadata"].get(SOCKET_TURN_TPM_RESERVATION_ID_KEY),
                    )
                )

        connection_logging: Final = RecordingLogging(
            model="gpt-5.4",
            messages=[],
            stream=False,
            call_type=CallTypes.aresponses_websocket.value,
            start_time=0,
            litellm_call_id="socket-open",
            function_id="socket-open",
        )
        connection_logging.litellm_params = {"metadata": {}, "litellm_metadata": {}}
        first, second, _ = _turn_frames()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=[_turn_completed(), _turn_completed(), Exception("socket closed")])
        handler: Final = _make_streaming(
            websocket=_ClientSocket(second),
            backend_ws=backend_ws,
            logging_obj=connection_logging,
            request_data={},
            first_message=first,
            token_limits=ResponsesWsTokenLimits(
                (_TurnTokenReservations(),), UserAPIKeyAuth(api_key="hashed-key", tpm_limit=1000), "gpt-5.4"
            ),
        )

        await handler.client_to_backend()
        await handler.backend_to_client()
        await asyncio.sleep(0)

        assert logged_reservations == [("reservation-1", "reservation-1"), ("reservation-2", "reservation-2")]

    @pytest.mark.asyncio
    @_RELAYS
    async def test_a_first_frame_past_the_key_s_tpm_limit_is_refused_and_holds_none_of_the_key_s_tokens(
        self, monkeypatch: pytest.MonkeyPatch, relay: _Relay
    ) -> None:
        from litellm.proxy.hooks.parallel_request_limiter_v3 import rate_limit_window_size

        websocket: Final = _ClientChainingOnEachReply(lambda _answer: json.dumps(_THREE_HUNDRED_TOKEN_FRAME))

        turns_sent, tokens_held = await _relay_on_a_tpm_limited_key(
            monkeypatch, relay, websocket, json.dumps(_FIVE_HUNDRED_TOKEN_FRAME), tpm_limit=400
        )

        assert [(status, error["type"]) for status, error in _errors(websocket)] == [(429, "rate_limit_exceeded")]
        assert _retry_afters(websocket) == [str(rate_limit_window_size())]
        assert (turns_sent, tokens_held) == (1, 300)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frame, refused, outcome",
        [
            ({"type": "response.create", **_FOUR_HUNDRED_INPUT_TOKENS, "generate": False}, False, (1, 400)),
            (
                {"type": "response.create", "response": {**_FOUR_HUNDRED_INPUT_TOKENS, "generate": False}},
                False,
                (1, 400),
            ),
            ({"type": "response.create", **_FOUR_HUNDRED_INPUT_TOKENS}, True, (0, 0)),
        ],
        ids=["flat-warmup", "nested-warmup", "generating-turn"],
    )
    async def test_a_warmup_frame_reserves_its_input_and_no_output_allowance(
        self,
        monkeypatch: pytest.MonkeyPatch,
        frame: dict[str, object],
        refused: bool,
        outcome: tuple[int, float],
    ) -> None:
        websocket: Final = _ClientChainingOnEachReply()

        relayed: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            _relay_natively,
            websocket,
            json.dumps(frame),
            tpm_limit=600,
            served_turn=partial(_turn_completed, 400, 0),
        )

        assert [(status, error["type"]) for status, error in _errors(websocket)] == (
            [(429, "rate_limit_exceeded")] if refused else []
        )
        assert relayed == outcome

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frame_cap, defaults, refused, outcome",
        [
            ({}, {"fill_missing": {"max_output_tokens": 16}}, False, (1, 400 + 16)),
            ({"max_output_tokens": 16}, {"overrides": {"max_output_tokens": 500}}, True, (0, 0)),
        ],
        ids=["deployment-fills-a-missing-cap", "deployment-overrides-the-frame-cap"],
    )
    async def test_a_native_turn_reserves_the_output_cap_the_deployment_defaults_send(
        self,
        monkeypatch: pytest.MonkeyPatch,
        frame_cap: dict[str, object],
        defaults: dict[str, dict[str, object]],
        refused: bool,
        outcome: tuple[int, float],
    ) -> None:
        from types import MappingProxyType

        websocket: Final = _ClientChainingOnEachReply()
        request_defaults: Final = ResponsesWebSocketRequestDefaults(
            fill_missing=MappingProxyType(defaults.get("fill_missing", {})),
            overrides=MappingProxyType(defaults.get("overrides", {})),
        )

        relayed: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            partial(_relay_natively, request_defaults=request_defaults),
            websocket,
            json.dumps({"type": "response.create", **_FOUR_HUNDRED_INPUT_TOKENS, **frame_cap}),
            tpm_limit=600,
            served_turn=partial(_turn_completed, 400, 0),
        )

        assert [(status, error["type"]) for status, error in _errors(websocket)] == (
            [(429, "rate_limit_exceeded")] if refused else []
        )
        assert relayed == outcome

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frame_cap, deployment_params, refused, outcome",
        [
            ({}, {"max_output_tokens": 16}, False, (1, 400 + 16)),
            ({"max_output_tokens": 16}, {"max_output_tokens": 500}, True, (0, 0)),
            ({"max_output_tokens": 16}, {"extra_body": {"max_output_tokens": 500}}, True, (0, 0)),
            (
                {"max_output_tokens": 16},
                {"max_output_tokens": 16, "extra_body": {"max_output_tokens": 500}},
                True,
                (0, 0),
            ),
        ],
        ids=[
            "deployment-sets-a-missing-cap",
            "deployment-replaces-the-frame-cap",
            "deployment-extra-body-replaces-the-frame-cap",
            "deployment-extra-body-beats-its-own-top-level-cap",
        ],
    )
    async def test_a_managed_turn_reserves_the_output_cap_the_deployment_sends(
        self,
        monkeypatch: pytest.MonkeyPatch,
        frame_cap: dict[str, object],
        deployment_params: dict[str, object],
        refused: bool,
        outcome: tuple[int, float],
    ) -> None:
        websocket: Final = _ClientChainingOnEachReply()

        relayed: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            partial(_relay_managed, deployment_params=deployment_params),
            websocket,
            json.dumps({"type": "response.create", **_FOUR_HUNDRED_INPUT_TOKENS, **frame_cap}),
            tpm_limit=600,
            served_turn=partial(_turn_completed, 400, 0),
        )

        assert [(status, error["type"]) for status, error in _errors(websocket)] == (
            [(429, "rate_limit_exceeded")] if refused else []
        )
        assert relayed == outcome

    @pytest.mark.asyncio
    @_RELAYS
    @pytest.mark.parametrize(
        "chained_turn, refused, turns_sent, tokens_held",
        [(_chained_on_the_reply, True, 1, 500), (_chained_on_another_sockets_response, False, 2, 1000)],
        ids=["served-by-this-socket", "unknown-to-this-socket"],
    )
    async def test_a_chained_turn_reserves_the_history_of_a_response_this_socket_served(
        self,
        monkeypatch: pytest.MonkeyPatch,
        relay: _Relay,
        chained_turn: Callable[[str], str],
        refused: bool,
        turns_sent: int,
        tokens_held: float,
    ) -> None:
        from litellm.proxy.hooks.parallel_request_limiter_v3 import rate_limit_window_size

        websocket: Final = _ClientChainingOnEachReply(chained_turn)

        outcome: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch, relay, websocket, json.dumps(_FIVE_HUNDRED_TOKEN_FRAME), tpm_limit=1400
        )

        assert [(status, error["type"]) for status, error in _errors(websocket)] == (
            [(429, "rate_limit_exceeded")] if refused else []
        )
        assert _retry_afters(websocket) == ([str(rate_limit_window_size())] if refused else [])
        assert outcome == (turns_sent, tokens_held)

    @pytest.mark.asyncio
    @_RELAYS
    @pytest.mark.parametrize(
        "cached_tokens, refused, outcome",
        [(1400, False, (2, 500 + 500 + (1500 - 1400 + 100))), (0, True, (1, 500))],
        ids=["mostly-cached-history", "uncached-history"],
    )
    async def test_a_chained_turn_reserves_only_the_history_the_limiter_charged_for(
        self,
        monkeypatch: pytest.MonkeyPatch,
        relay: _Relay,
        cached_tokens: int,
        refused: bool,
        outcome: tuple[int, float],
    ) -> None:
        websocket: Final = _ClientChainingOnEachReply(_chained_on_the_reply)

        relayed: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            relay,
            websocket,
            json.dumps(_FIVE_HUNDRED_TOKEN_FRAME),
            tpm_limit=2000,
            served_turn=partial(_turn_completed, 1500, 100, cached_tokens=cached_tokens),
        )

        assert [(status, error["type"]) for status, error in _errors(websocket)] == (
            [(429, "rate_limit_exceeded")] if refused else []
        )
        assert relayed == outcome

    @pytest.mark.asyncio
    @_RELAYS
    @pytest.mark.parametrize(
        "counts_cached_tokens, team_model_held",
        [(True, 500 + 500 + (1500 + 100)), (False, 500 + 500 + (1500 - 1400 + 100))],
        ids=["team-counts-cached-tokens", "team-leaves-cached-tokens-out"],
    )
    async def test_a_chained_turn_reserves_the_history_the_team_model_limit_charges_for(
        self,
        monkeypatch: pytest.MonkeyPatch,
        relay: _Relay,
        counts_cached_tokens: bool,
        team_model_held: int,
    ) -> None:
        websocket: Final = _ClientChainingOnEachReply(_chained_on_the_reply)

        relayed: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            relay,
            websocket,
            json.dumps(_FIVE_HUNDRED_TOKEN_FRAME),
            tpm_limit=100_000,
            served_turn=partial(_turn_completed, 1500, 100, cached_tokens=1400),
            team_metadata={
                "model_tpm_limit": {"gpt-4o": 100_000},
                "model_tpm_limit_counts_cached_tokens": {"gpt-4o": counts_cached_tokens},
            },
            held_window=("model_per_team", f"{_TPM_TEAM}:gpt-4o"),
        )

        assert _errors(websocket) == []
        assert relayed == (2, team_model_held)

    @pytest.mark.asyncio
    @_RELAYS
    @pytest.mark.parametrize(
        "cached_tokens, uncached_history",
        [(None, 600 + 200 - 200), (300, 600 + 200 - 300), (100, 600 + 200 - 200)],
        ids=["nothing-cached", "instructions-and-history-cached", "part-of-the-instructions-cached"],
    )
    async def test_a_chained_turn_that_resends_its_instructions_reserves_them_once(
        self, monkeypatch: pytest.MonkeyPatch, relay: _Relay, cached_tokens: int | None, uncached_history: int
    ) -> None:
        websocket: Final = _ClientChainingOnEachReply(_chained_on_the_reply_resending_its_instructions)
        served_with_its_instructions: Final = partial(
            _turn_completed, 600, 200, _TWO_HUNDRED_TOKEN_INSTRUCTIONS, cached_tokens=cached_tokens
        )

        outcome: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            relay,
            websocket,
            json.dumps({**_FIVE_HUNDRED_TOKEN_FRAME, "instructions": _TWO_HUNDRED_TOKEN_INSTRUCTIONS}),
            tpm_limit=2100,
            served_turn=served_with_its_instructions,
        )

        assert _errors(websocket) == []
        assert outcome == (2, 700 + 700 + uncached_history)

    @pytest.mark.asyncio
    @_RELAYS
    async def test_a_turn_whose_provider_fails_before_answering_gives_back_its_tpm_reservation(
        self, monkeypatch: pytest.MonkeyPatch, relay: _Relay
    ) -> None:
        outcome: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            relay,
            _ClientSocket(),
            json.dumps(_FIVE_HUNDRED_TOKEN_FRAME),
            tpm_limit=1000,
            served_turn=_provider_down,
        )

        assert outcome == (1, 0)

    @pytest.mark.asyncio
    @_RELAYS
    async def test_a_turn_whose_client_leaves_before_its_terminal_event_keeps_its_tpm_reservation_past_the_close(
        self, monkeypatch: pytest.MonkeyPatch, relay: _Relay
    ) -> None:
        outcome: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            relay,
            _ClientLeavingOnTheFirstEvent(),
            json.dumps(_FIVE_HUNDRED_TOKEN_FRAME),
            tpm_limit=1000,
            served_turn=lambda: _TURN_CREATED,
            closed=True,
        )

        assert outcome == (1, 500)

    @pytest.mark.asyncio
    async def test_a_managed_turn_whose_client_leaves_after_its_usage_log_was_queued_holds_only_its_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outcome: Final = await _relay_on_a_tpm_limited_key(
            monkeypatch,
            partial(_relay_managed, answer=_usage_logged_before_the_done_events),
            _ClientLeavingAtTheDoneEvents(),
            json.dumps(_FIVE_HUNDRED_TOKEN_FRAME),
            tpm_limit=1000,
            served_turn=partial(_turn_completed, 150, 50),
            closed=True,
        )

        assert outcome == (1, 200)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "minute_tokens, forwarded, refusals",
        [(999, ["one", "two", "three"], []), (1000, [], [(429, "rate_limit_exceeded")] * 3)],
        ids=["below-the-key-tpm-limit", "at-the-key-tpm-limit"],
    )
    async def test_native_socket_refuses_every_turn_once_the_legacy_limiter_sees_the_key_minute_at_its_tpm_limit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        minute_tokens: int,
        forwarded: list[str],
        refusals: list[tuple[int, str]],
    ) -> None:
        from unittest.mock import patch

        import litellm
        from litellm.caching.caching import DualCache
        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
        from litellm.proxy.utils import InternalUsageCache

        opened_at: Final = datetime(2026, 1, 1, 12, 34, 56)
        legacy_limiter: Final = PROXY_MaxParallelRequestsHandler(
            internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: opened_at
        )
        bucket: Final = f"hashed-key::{opened_at.strftime('%Y-%m-%d-%H-%M')}::request_count"
        minute_usage: Final = {"current_requests": 1, "current_tpm": minute_tokens, "current_rpm": 1}
        await legacy_limiter.internal_usage_cache.async_set_cache(
            key=bucket, value=dict(minute_usage), litellm_parent_otel_span=None
        )
        monkeypatch.setattr(litellm, "callbacks", [legacy_limiter])
        provider: Final = _ProviderResponsesSocket()
        config: Final = MagicMock(spec=OpenAIResponsesAPIConfig)
        config.supports_native_websocket.return_value = True
        config.model_in_websocket_url.return_value = True
        config.get_websocket_url.return_value = "wss://api.openai.com/v1/responses"
        config.validate_environment.return_value = {}
        logging_obj: Final = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)

        with patch("websockets.connect", provider.connect):
            await BaseLLMHTTPHandler().async_responses_websocket(
                model="gpt-5.4",
                websocket=websocket,
                logging_obj=logging_obj,
                responses_api_provider_config=config,
                api_key="sk-test",
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", tpm_limit=1000),
                first_message=first,
            )

        assert [frame["input"] for frame in provider.sent] == forwarded
        assert [(status, error["type"]) for status, error in _errors(websocket)] == refusals
        assert (
            await legacy_limiter.internal_usage_cache.async_get_cache(key=bucket, litellm_parent_otel_span=None)
            == minute_usage
        )

    @pytest.mark.asyncio
    async def test_native_relay_runs_the_guardrail_before_the_deployment_counts_a_turn(self):
        from unittest.mock import AsyncMock

        first, second, third = _turn_frames()
        turn_admission: Final = _admission_refusing_the_next_turn()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        websocket: Final = _ClientSocket(second, third)
        handler: Final = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            frame_guard=_guard_blocking("two"),
            turn_admission=turn_admission,
        )

        await handler.client_to_backend()

        assert [json.loads(call.args[0]) for call in backend_ws.send.await_args_list] == [json.loads(first)]
        assert turn_admission.await_count == 1
        assert [(status, error["type"]) for status, error in _errors(websocket)] == [
            (400, "invalid_request_error"),
            (429, "rate_limit_exceeded"),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "refund_failure", [None, RuntimeError("quota store down")], ids=["refunds", "refund_fails"]
    )
    async def test_native_relay_refunds_the_project_charge_of_a_refused_turn(
        self, refund_failure: Exception | None
    ) -> None:
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)
        refund, errors_heard_before_refund = _refund_noting_errors_heard(websocket, refund_failure)
        quota_callback: Final = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(return_value=refund)
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        handler: Final = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            quota_callbacks=[quota_callback],
            turn_admission=_admission_refusing_the_next_turn(),
        )

        await handler.client_to_backend()

        refund.assert_awaited_once_with(0, 0)
        assert errors_heard_before_refund.result() == 1
        assert [json.loads(call.args[0])["input"] for call in backend_ws.send.await_args_list] == ["one", "three"]
        assert [status for status, _ in _errors(websocket)] == [429]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("returned", [True, lambda: None], ids=["truthy_value", "sync_callable"])
    async def test_a_quota_callback_returning_no_async_refund_yields_no_refund(self, returned: object) -> None:
        from litellm.responses.streaming_iterator import _enforce_frame_project_quota

        quota_callback: Final = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(return_value=returned)

        refunds: Final = await _enforce_frame_project_quota([quota_callback], None, "gpt-4o", _turn_frames()[0])

        assert quota_callback.enforce_project_io_token_quota_for_frame.await_count == 1
        assert refunds == ()

    @pytest.mark.asyncio
    async def test_managed_relay_refunds_the_project_charge_of_a_refused_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        async def fake_aresponses(*args: object, **kwargs: object):
            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)
        refund, errors_heard_before_refund = _refund_noting_errors_heard(websocket)
        quota_callback: Final = MagicMock()
        quota_callback.enforce_project_io_token_quota_for_frame = AsyncMock(return_value=refund)
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            first_message=first,
            quota_callbacks=[quota_callback],
            turn_admission=_admission_refusing_the_next_turn(),
        )

        await handler.run()

        refund.assert_awaited_once_with(0, 0)
        assert errors_heard_before_refund.result() == 1
        assert [status for status, _ in _errors(websocket)] == [429]

    @pytest.mark.asyncio
    async def test_managed_relay_runs_the_guardrail_before_the_deployment_counts_a_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        answered: Final[list[object]] = []

        async def fake_aresponses(*args: object, **kwargs: object):
            answered.append(kwargs.get("input"))

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        first, second, third = _turn_frames()
        turn_admission: Final = _admission_refusing_the_next_turn()
        websocket: Final = _ClientSocket(second, third)
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            first_message=first,
            frame_guard=_guard_blocking("two"),
            turn_admission=turn_admission,
        )

        await handler.run()

        assert answered == ["one"]
        assert turn_admission.await_count == 1
        assert [(status, error["type"]) for status, error in _errors(websocket)] == [
            (400, "invalid_request_error"),
            (429, "rate_limit_exceeded"),
        ]

    @pytest.mark.asyncio
    async def test_native_relay_bills_a_refused_turn_and_returns_it_as_the_close_time_failure(self):
        from unittest.mock import AsyncMock

        from litellm.exceptions import RateLimitError

        first, second, third = _turn_frames()
        refusal: Final = RateLimitError(message="crossed budget", llm_provider="", model="")
        bill_refusal: Final = AsyncMock()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.close = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=asyncio.Event().wait)
        handler: Final = _make_streaming(
            websocket=_ClientSocket(second, third),
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            frame_guard=_guard_recording(bill_refusal),
            turn_admission=AsyncMock(side_effect=[refusal, {}]),
        )

        close_time_failure: Final = await handler.bidirectional_forward()

        assert [json.loads(sent.args[0])["input"] for sent in backend_ws.send.await_args_list] == ["one", "three"]
        bill_refusal.assert_awaited_once_with(refusal)
        assert close_time_failure is refusal

    @pytest.mark.asyncio
    async def test_native_relay_forwards_no_later_turn_until_the_refused_turn_is_billed(self):
        from unittest.mock import AsyncMock

        from litellm.exceptions import RateLimitError

        first, second, third = _turn_frames()
        events: Final[list[str]] = []

        async def bill_refusal(rejection: Exception) -> None:
            await asyncio.sleep(0.01)
            events.append("billed")

        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock(side_effect=lambda frame: events.append(json.loads(frame)["input"]))
        backend_ws.close = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=asyncio.Event().wait)
        handler: Final = _make_streaming(
            websocket=_ClientSocket(second, third),
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            frame_guard=_guard_recording(AsyncMock(side_effect=bill_refusal)),
            turn_admission=AsyncMock(
                side_effect=[RateLimitError(message="crossed budget", llm_provider="", model=""), {}]
            ),
        )

        _ = await handler.bidirectional_forward()

        assert events == ["one", "billed", "three"]

    @pytest.mark.asyncio
    async def test_a_refused_turn_is_recorded_even_when_the_relay_is_cancelled_while_answering_it(self):
        from unittest.mock import AsyncMock

        from litellm.exceptions import RateLimitError

        first, second, third = _turn_frames()
        refusal: Final = RateLimitError(message="crossed budget", llm_provider="", model="")
        bill_refusal: Final = AsyncMock()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.close = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=asyncio.Event().wait)
        client: Final = _StalledClientSocket(second, third)
        handler: Final = _make_streaming(
            websocket=client,
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            frame_guard=_guard_recording(bill_refusal),
            turn_admission=AsyncMock(side_effect=[refusal, {}]),
        )
        relay: Final = asyncio.ensure_future(handler.bidirectional_forward())
        await asyncio.wait_for(client.send_started.wait(), timeout=1)

        relay.cancel()
        with pytest.raises(asyncio.CancelledError):
            await relay

        bill_refusal.assert_awaited_once_with(refusal)

    @pytest.mark.asyncio
    async def test_managed_relay_bills_a_refused_turn_and_returns_it_as_the_close_time_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from unittest.mock import AsyncMock

        import litellm
        from litellm.exceptions import RateLimitError
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        answered: Final[list[object]] = []

        async def fake_aresponses(*args: object, **kwargs: object):
            answered.append(kwargs.get("input"))

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        first, second, third = _turn_frames()
        refusal: Final = RateLimitError(message="crossed budget", llm_provider="", model="")
        bill_refusal: Final = AsyncMock()
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=_ClientSocket(second, third),
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            first_message=first,
            frame_guard=_guard_recording(bill_refusal),
            turn_admission=AsyncMock(side_effect=[refusal, {}]),
        )

        close_time_failure: Final = await handler.run()

        assert answered == ["one", "three"]
        bill_refusal.assert_awaited_once_with(refusal)
        assert close_time_failure is refusal

    @pytest.mark.asyncio
    async def test_native_relay_answers_a_crashed_turn_check_with_a_500_and_keeps_serving(self):
        from unittest.mock import AsyncMock

        first, second, third = _turn_frames()
        backend_ws: Final = MagicMock()
        backend_ws.send = AsyncMock()
        backend_ws.close = AsyncMock()
        backend_ws.recv = AsyncMock(side_effect=asyncio.Event().wait)
        websocket: Final = _ClientSocket(second, third)
        handler: Final = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={},
            first_message=first,
            turn_admission=_admission_crashing_the_next_turn(),
        )

        failure: Final = await handler.bidirectional_forward()

        assert isinstance(failure, ValueError)
        assert [json.loads(call.args[0]) for call in backend_ws.send.await_args_list] == [
            json.loads(first),
            json.loads(third),
        ]
        assert _errors(websocket) == [(500, {"type": "server_error", "message": "custom check failed"})]
        assert websocket.close_code is None

    @pytest.mark.asyncio
    async def test_managed_relay_answers_a_crashed_turn_check_with_a_500_and_keeps_serving(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        answered: Final[list[object]] = []

        async def fake_aresponses(*args: object, **kwargs: object):
            answered.append(kwargs.get("input"))

            async def _empty():
                return
                yield

            return _empty()

        monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
        first, second, third = _turn_frames()
        websocket: Final = _ClientSocket(second, third)
        handler: Final = ManagedResponsesWebSocketHandler(
            websocket=websocket,
            model="test-model",
            logging_obj=Logging(
                model="test-model",
                messages=[],
                stream=True,
                call_type="aresponses",
                start_time=0,
                litellm_call_id="test-id",
                function_id="test-func",
            ),
            first_message=first,
            turn_admission=_admission_crashing_the_next_turn(),
        )

        failure: Final = await handler.run()

        assert isinstance(failure, ValueError)
        assert answered == ["one", "three"]
        assert _errors(websocket) == [(500, {"type": "server_error", "message": "custom check failed"})]
        assert websocket.close_code is None


def _deployment_defaults():
    from types import MappingProxyType

    from litellm.types.responses.streaming_websocket import ResponsesWebSocketRequestDefaults

    return ResponsesWebSocketRequestDefaults(
        fill_missing=MappingProxyType({"reasoning": {"effort": "high"}, "service_tier": "priority"}),
        overrides=MappingProxyType({"provider_default": "configured"}),
    )


_ASK_FOR_THE_DATE: Final = {"role": "user", "content": "Run date"}
_DATE_CALL: Final = {
    "type": "function_call",
    "id": "fc_date",
    "call_id": "call_date",
    "name": "shell",
    "arguments": "{}",
}
_DATE_CALL_OUTPUT: Final = {"type": "function_call_output", "call_id": "call_date", "output": "2026-12-15"}
_OPENAI_DEADLINE: Final = {
    "type": "reasoning_deadline",
    "id": "rd_from_openai",
    "deadline": "2026-12-16T09:22:30Z",
    "reason": "activated",
}
_OPENAI_TIME_REMINDER: Final = {
    "type": "current_time_reminder",
    "id": "ctr_from_openai",
    "current_time": "2026-12-15T09:22:30Z",
}


def _turn_completed_with(output: tuple[Mapping[str, object], ...]) -> str:
    return json.dumps(
        {
            "type": "response.completed",
            "response": {
                "id": "resp_turn",
                "status": "completed",
                "output": list(output),
                "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
            },
        }
    )


def _history_resent(*items: Mapping[str, object]) -> Callable[[str], str]:
    return lambda _completed_id: json.dumps(
        {"type": "response.create", "model": "astra-persistent", "input": list(items)}
    )


def _timing_items_sent(frame: Mapping[str, object]) -> list[object]:
    return [item for item in frame["input"] if item.get("type") in ("reasoning_deadline", "current_time_reminder")]


async def _relay_on_a_persistent_deployment(
    monkeypatch: pytest.MonkeyPatch,
    first_input: list[Mapping[str, object]],
    provider_outputs: tuple[tuple[Mapping[str, object], ...], ...],
    *later_turns: Callable[[str], str],
) -> list[dict[str, object]]:
    from unittest.mock import patch

    from litellm import Router

    monkeypatch.setenv("LITELLM_RUST", "false")
    provider: Final = _ProviderResponsesSocket(partial(next, iter(tuple(map(_turn_completed_with, provider_outputs)))))
    router: Final = Router(
        model_list=[
            {
                "model_name": "astra-persistent",
                "litellm_params": {
                    "model": "openai/gpt-6.3-astra",
                    "api_key": "<API_KEY>",
                    "reasoning_effort": {"experimental": {"persistent": {"deadline": "24h"}}},
                },
            }
        ]
    )

    with patch("websockets.connect", provider.connect):
        await router._aresponses_websocket(
            model="astra-persistent",
            websocket=_ClientChainingOnEachReply(*later_turns),
            first_message=json.dumps({"type": "response.create", "model": "astra-persistent", "input": first_input}),
        )
    return provider.sent


class TestNativeWebSocketDeploymentDefaults:
    """The native relay merges deployment litellm_params into every response.create like HTTP does."""

    def test_builder_maps_router_kwargs_like_the_http_path(self):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        defaults = _build_responses_websocket_request_defaults(
            {
                "model": "gpt-5-pro",
                "reasoning_effort": "high",
                "service_tier": "priority",
                "extra_body": {"provider_default": "configured"},
                "temperature": None,
                "timeout": 600,
                "max_retries": 2,
                "caching": False,
                "custom_llm_provider": "openai",
                "litellm_metadata": {"user_api_key": "hashed"},
                "user_api_key_dict": MagicMock(),
                "litellm_logging_obj": MagicMock(),
                "websocket": MagicMock(),
            }
        )

        assert dict(defaults.fill_missing) == {"reasoning": {"effort": "high"}, "service_tier": "priority"}
        assert dict(defaults.overrides) == {"provider_default": "configured"}

    def test_builder_keeps_explicit_reasoning_over_reasoning_effort(self):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        defaults = _build_responses_websocket_request_defaults(
            {"model": "gpt-5-pro", "reasoning": {"effort": "low"}, "reasoning_effort": "high"}
        )

        assert dict(defaults.fill_missing) == {"reasoning": {"effort": "low"}}
        assert dict(defaults.overrides) == {}

    def test_builder_copies_dict_valued_reasoning_effort_like_the_http_path(self):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        defaults = _build_responses_websocket_request_defaults(
            {"model": "gpt-5-pro", "reasoning_effort": {"effort": "xhigh", "summary": "auto"}}
        )

        assert dict(defaults.fill_missing) == {"reasoning": {"effort": "xhigh", "summary": "auto"}}

    @pytest.mark.parametrize(
        ("extra_body", "sends_persistent_setup"),
        [({}, True), ({"reasoning": {"effort": "low"}}, False)],
        ids=["persistent-reasoning-effort", "extra-body-reasoning-wins"],
    )
    def test_builder_lets_extra_body_reasoning_replace_persistent_reasoning_effort_like_the_http_path(
        self, extra_body: Mapping[str, object], sends_persistent_setup: bool
    ):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        persistent: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
        defaults = _build_responses_websocket_request_defaults(
            {"model": "gpt-6.3-astra", "reasoning_effort": persistent, "extra_body": extra_body}
        )
        turn = defaults.merged_into(
            {
                "type": "response.create",
                "input": [
                    {"role": "user", "content": "Run date"},
                    {"type": "function_call", "call_id": "call_date", "name": "shell", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "call_date", "output": "2026-12-15"},
                ],
            }
        )

        assert turn["reasoning"] == (persistent if sends_persistent_setup else extra_body["reasoning"])
        assert bool(_timing_items_sent(turn)) is sends_persistent_setup
        assert ({"type": "clock"} in turn.get("tools", [])) is sends_persistent_setup

    @pytest.mark.parametrize("reasoning_effort", [5, ["low"], "hgih"])
    def test_builder_forwards_non_enum_reasoning_effort_like_the_http_path(
        self, reasoning_effort: int | list[str] | str
    ):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        defaults = _build_responses_websocket_request_defaults(
            {"model": "gpt-5-pro", "reasoning_effort": reasoning_effort}
        )

        assert dict(defaults.fill_missing) == {"reasoning": {"effort": reasoning_effort}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("turn", "expected_input_types"),
        [
            (
                {
                    "input": [
                        {"role": "user", "content": "Run date"},
                        {"type": "function_call", "call_id": "call_date", "name": "shell", "arguments": "{}"},
                        {"type": "function_call_output", "call_id": "call_date", "output": "2026-12-15"},
                    ]
                },
                ["message", "reasoning_deadline", "current_time_reminder", "function_call", "function_call_output"],
            ),
            (
                {
                    "previous_response_id": "resp_stored",
                    "input": [{"type": "function_call_output", "call_id": "call_date", "output": "2026-12-15"}],
                },
                ["function_call_output"],
            ),
        ],
        ids=["history-sent-back", "stored-continuation"],
    )
    async def test_persistent_deployment_turn_gets_persistent_reasoning_and_the_clock_like_http(
        self, turn: dict[str, object], expected_input_types: list[str]
    ):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        persistent: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
        shell_tool: Final = {"type": "function", "name": "shell", "parameters": {"type": "object"}}
        handler: Final = _make_streaming(
            authorized_model="gpt-6.3-astra",
            request_defaults=_build_responses_websocket_request_defaults(
                {"model": "gpt-6.3-astra", "reasoning_effort": persistent}
            ),
        )

        forwarded: Final = json.loads(
            await handler._mask_response_create(
                json.dumps(
                    {
                        "type": "response.create",
                        "model": "gpt-6.3-astra",
                        "reasoning": {"effort": "low", "summary": "auto"},
                        "tools": [shell_tool],
                        **turn,
                    }
                )
            )
        )

        assert forwarded["reasoning"] == {**persistent, "summary": "auto"}
        assert forwarded["tools"] == [shell_tool, {"type": "clock"}]
        assert [item.get("type", "message") for item in forwarded["input"]] == expected_input_types

    @pytest.mark.asyncio
    async def test_persistent_deployment_turn_without_client_reasoning_gets_the_clock(self):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        persistent: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
        handler: Final = _make_streaming(
            authorized_model="gpt-6.3-astra",
            request_defaults=_build_responses_websocket_request_defaults(
                {"model": "gpt-6.3-astra", "reasoning_effort": persistent}
            ),
        )

        forwarded: Final = json.loads(
            await handler._mask_response_create(
                json.dumps({"type": "response.create", "model": "gpt-6.3-astra", "input": "hi"})
            )
        )

        assert forwarded == {
            "type": "response.create",
            "model": "gpt-6.3-astra",
            "input": "hi",
            "reasoning": persistent,
            "tools": [{"type": "clock"}],
        }

    @pytest.mark.asyncio
    async def test_persistent_deployment_leaves_a_client_persistent_turn_as_sent(self):
        from litellm.responses.main import _build_responses_websocket_request_defaults

        handler: Final = _make_streaming(
            authorized_model="gpt-6.3-astra",
            request_defaults=_build_responses_websocket_request_defaults(
                {"model": "gpt-6.3-astra", "reasoning_effort": {"experimental": {"persistent": {"deadline": "24h"}}}}
            ),
        )
        frame: Final = json.dumps(
            {
                "type": "response.create",
                "model": "gpt-6.3-astra",
                "input": "hi",
                "reasoning": {"experimental": {"persistent": {"deadline": "2h"}}},
            }
        )

        assert await handler._mask_response_create(frame) is frame

    @pytest.mark.asyncio
    async def test_persistent_deployment_resends_the_deadline_openai_gave_the_socket(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        sent: Final = await _relay_on_a_persistent_deployment(
            monkeypatch,
            [_ASK_FOR_THE_DATE],
            ((_OPENAI_DEADLINE, _OPENAI_TIME_REMINDER, _DATE_CALL), ()),
            _history_resent(_ASK_FOR_THE_DATE, _DATE_CALL, _DATE_CALL_OUTPUT),
        )

        assert [frame["input"] for frame in sent] == [
            [_ASK_FOR_THE_DATE],
            [_ASK_FOR_THE_DATE, _OPENAI_DEADLINE, _OPENAI_TIME_REMINDER, _DATE_CALL, _DATE_CALL_OUTPUT],
        ]

    @pytest.mark.asyncio
    async def test_persistent_deployment_keeps_the_deadline_it_first_sent_on_the_socket(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        compacted_start: Final = {"role": "user", "content": "Summary of earlier turns: the user asked for the date"}

        first, later = await _relay_on_a_persistent_deployment(
            monkeypatch,
            [_ASK_FOR_THE_DATE, _DATE_CALL, _DATE_CALL_OUTPUT],
            ((_OPENAI_TIME_REMINDER,), ()),
            _history_resent(compacted_start, _DATE_CALL, _DATE_CALL_OUTPUT),
        )

        assert [item["type"] for item in _timing_items_sent(first)] == ["reasoning_deadline", "current_time_reminder"]
        assert _timing_items_sent(later) == _timing_items_sent(first)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "expected_reasoning", "expected_tools"),
        [
            ("openai/gpt-6.2-astra", {"effort": "low"}, None),
            ("openai/gpt-6.3-astra", {"experimental": {"persistent": {"deadline": "24h"}}}, [{"type": "clock"}]),
        ],
        ids=["model-without-persistent-reasoning", "model-with-persistent-reasoning"],
    )
    async def test_drop_params_persistent_deployment_keeps_the_client_effort_where_the_model_lacks_it(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        expected_reasoning: dict[str, object],
        expected_tools: list[dict[str, object]] | None,
    ):
        from unittest.mock import patch

        from litellm import Router

        monkeypatch.setenv("LITELLM_RUST", "false")
        provider: Final = _ProviderResponsesSocket(partial(next, iter((_turn_completed_with(()),))))
        router: Final = Router(
            model_list=[
                {
                    "model_name": "astra-persistent",
                    "litellm_params": {
                        "model": model,
                        "api_key": "<API_KEY>",
                        "drop_params": True,
                        "reasoning_effort": {"experimental": {"persistent": {"deadline": "24h"}}},
                    },
                }
            ]
        )

        with patch("websockets.connect", provider.connect):
            await router._aresponses_websocket(
                model="astra-persistent",
                websocket=_ClientChainingOnEachReply(),
                first_message=json.dumps(
                    {
                        "type": "response.create",
                        "model": "astra-persistent",
                        "input": [_ASK_FOR_THE_DATE],
                        "reasoning": {"effort": "low"},
                    }
                ),
            )

        [sent] = provider.sent
        assert sent["reasoning"] == expected_reasoning
        assert sent.get("tools") == expected_tools

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("deployment_effort", "client_fields", "expected_reasoning"),
        [
            ({"effort": "high", "mode": "fast"}, {"reasoning": {"effort": "low"}}, {"effort": "low"}),
            (
                {"experimental": {"persistent": {"deadline": "24h"}}},
                {"reasoning": {"effort": "low"}},
                {"effort": "low"},
            ),
            (
                {"experimental": {"persistent": {"deadline": "24h"}}},
                {},
                {"experimental": {"persistent": {"deadline": "24h"}}},
            ),
        ],
        ids=[
            "reasoning-dict-with-client-effort",
            "persistent-with-client-effort",
            "persistent-without-client-reasoning",
        ],
    )
    async def test_managed_relay_sends_a_backend_that_ignores_persistence_no_clock_or_deadline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respx_mock: respx.MockRouter,
        deployment_effort: dict[str, object],
        client_fields: dict[str, object],
        expected_reasoning: dict[str, object],
    ):
        import litellm
        from litellm import Router

        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.delenv("XAI_API_BASE", raising=False)
        litellm.in_memory_llm_clients_cache.flush_cache()
        provider: Final = respx_mock.post("https://api.x.ai/v1/responses").mock(side_effect=_provider_turn_stream)
        router: Final = Router(
            model_list=[
                {
                    "model_name": "grok",
                    "litellm_params": {
                        "model": "xai/grok-4.7-latest",
                        "api_key": "<API_KEY>",
                        "reasoning_effort": deployment_effort,
                    },
                }
            ]
        )

        await router._aresponses_websocket(
            model="grok",
            websocket=_ClientSocket(),
            first_message=json.dumps(
                {"type": "response.create", "model": "grok", "input": [_ASK_FOR_THE_DATE], **client_fields}
            ),
        )

        [call] = provider.calls
        sent: Final = json.loads(call.request.read())
        assert sent["reasoning"] == expected_reasoning
        assert sent.get("tools") in (None, [])
        assert [item.get("type", "message") for item in sent["input"]] == ["message"]

    @pytest.mark.asyncio
    async def test_extra_body_type_key_never_replaces_the_frame_type(self):
        from types import MappingProxyType

        from litellm.types.responses.streaming_websocket import ResponsesWebSocketRequestDefaults

        handler = _make_streaming(
            authorized_model="gpt-5-pro",
            request_defaults=ResponsesWebSocketRequestDefaults(
                fill_missing=MappingProxyType({}),
                overrides=MappingProxyType({"type": "session.update", "provider_default": "configured"}),
            ),
        )

        forwarded = json.loads(
            await handler._mask_response_create(
                json.dumps({"type": "response.create", "model": "gpt-5-pro", "input": "hi"})
            )
        )

        assert forwarded == {
            "type": "response.create",
            "model": "gpt-5-pro",
            "input": "hi",
            "provider_default": "configured",
        }

    @pytest.mark.asyncio
    async def test_flat_frame_gets_defaults_client_keys_win_extra_body_overrides(self):
        handler = _make_streaming(authorized_model="gpt-5-pro", request_defaults=_deployment_defaults())

        forwarded = json.loads(
            await handler._mask_response_create(
                json.dumps(
                    {
                        "type": "response.create",
                        "model": "gpt-5-pro",
                        "input": "Say hello",
                        "service_tier": "default",
                        "provider_default": "client",
                    }
                )
            )
        )

        assert forwarded == {
            "type": "response.create",
            "model": "gpt-5-pro",
            "input": "Say hello",
            "service_tier": "default",
            "provider_default": "configured",
            "reasoning": {"effort": "high"},
        }

    @pytest.mark.asyncio
    async def test_nested_response_frame_gets_defaults_inside_response(self):
        handler = _make_streaming(authorized_model="gpt-5-pro", request_defaults=_deployment_defaults())

        forwarded = json.loads(
            await handler._mask_response_create(
                json.dumps({"type": "response.create", "response": {"model": "gpt-5-pro", "input": "hi"}})
            )
        )

        assert forwarded == {
            "type": "response.create",
            "response": {
                "model": "gpt-5-pro",
                "input": "hi",
                "reasoning": {"effort": "high"},
                "service_tier": "priority",
                "provider_default": "configured",
            },
        }

    @pytest.mark.asyncio
    async def test_frames_that_need_nothing_pass_through_untouched(self):
        handler = _make_streaming(authorized_model="gpt-5-pro", request_defaults=_deployment_defaults())
        cancel_frame = json.dumps({"type": "response.cancel"})
        complete_frame = json.dumps(
            {
                "type": "response.create",
                "model": "gpt-5-pro",
                "input": "hi",
                "reasoning": {"effort": "high"},
                "service_tier": "priority",
                "provider_default": "configured",
            }
        )

        assert await handler._mask_response_create(cancel_frame) is cancel_frame
        assert await handler._mask_response_create(complete_frame) is complete_frame

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", (False, True), ids=("flat", "nested"))
    async def test_saved_output_item_with_a_null_created_by_is_forwarded_without_it(self, nested: bool):
        handler: Final = _make_streaming(authorized_model="gpt-5-pro")
        compaction: Final = {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"}
        user_turn: Final = {"role": "user", "content": "hi"}
        request: Final = {"model": "gpt-5-pro", "input": [{**compaction, "created_by": None}, user_turn]}
        frame: Final = (
            {"type": "response.create", "response": request} if nested else {"type": "response.create", **request}
        )

        forwarded: Final = json.loads(await handler._mask_response_create(json.dumps(frame)))

        assert (forwarded["response"] if nested else forwarded)["input"] == [compaction, user_turn]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", (False, True), ids=("flat", "nested"))
    async def test_gemini_function_call_is_forwarded_without_its_thought_signature(self, nested: bool):
        handler: Final = _make_streaming(authorized_model="gpt-6.2-sol", custom_llm_provider="openai")
        signed_call_id: Final = "call_7__thought__CsEBAXLI2nw"
        call_fields: Final = {"type": "function_call", "name": "get_weather", "arguments": "{}"}
        request: Final = {
            "model": "gpt-6.2-sol",
            "input": [
                {
                    **call_fields,
                    "id": f"fc_{signed_call_id}",
                    "call_id": signed_call_id,
                    "provider_specific_fields": {"thought_signature": "CsEBAXLI2nw"},
                },
                {"type": "function_call_output", "call_id": signed_call_id, "output": "18C"},
            ],
        }
        frame: Final = (
            {"type": "response.create", "response": request} if nested else {"type": "response.create", **request}
        )

        forwarded: Final = json.loads(await handler._mask_response_create(json.dumps(frame)))

        assert (forwarded["response"] if nested else forwarded)["input"] == [
            {**call_fields, "id": "fc_call_7", "call_id": "call_7"},
            {"type": "function_call_output", "call_id": "call_7", "output": "18C"},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", (False, True), ids=("flat", "nested"))
    async def test_resent_gemini_web_searches_are_left_out_of_the_forwarded_frame(self, nested: bool) -> None:
        handler: Final = _make_streaming(authorized_model="gpt-6.2-sol", custom_llm_provider="openai")
        question: Final = {"role": "user", "content": "Find a fruit tree"}
        follow_up: Final = {"role": "user", "content": "Which one fruits first?"}
        searches: Final = [search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon", "fig"])]
        request: Final = {"model": "gpt-6.2-sol", "input": [question, *searches, follow_up]}
        frame: Final = (
            {"type": "response.create", "response": request} if nested else {"type": "response.create", **request}
        )

        forwarded: Final = json.loads(await handler._mask_response_create(json.dumps(frame)))

        assert (forwarded["response"] if nested else forwarded)["input"] == [question, follow_up]

    @pytest.mark.asyncio
    async def test_gemini_function_call_keeps_its_thought_signature_on_a_gemini_deployment(self):
        handler: Final = _make_streaming(authorized_model="gemini-3.8-flash", custom_llm_provider="openai")
        signed_call_id: Final = "call_7__thought__CsEBAXLI2nw"
        signed_input: Final = [
            {
                "type": "function_call",
                "name": "get_weather",
                "arguments": "{}",
                "id": f"fc_{signed_call_id}",
                "call_id": signed_call_id,
                "provider_specific_fields": {"thought_signature": "CsEBAXLI2nw"},
            },
            {"type": "function_call_output", "call_id": signed_call_id, "output": "18C"},
        ]
        frame: Final = {"type": "response.create", "model": "gemini-3.8-flash", "input": signed_input}

        forwarded: Final = json.loads(await handler._mask_response_create(json.dumps(frame)))

        assert forwarded["input"] == signed_input

    @pytest.mark.asyncio
    async def test_saved_reasoning_item_is_forwarded_without_its_null_fields(self):
        handler: Final = _make_streaming(authorized_model="gpt-5-pro")
        reasoning: Final = {"id": "rs_1", "type": "reasoning", "summary": []}
        frame: Final = {
            "type": "response.create",
            "model": "gpt-5-pro",
            "input": [{**reasoning, "status": None, "content": None, "encrypted_content": None}],
        }

        forwarded: Final = json.loads(await handler._mask_response_create(json.dumps(frame)))

        assert forwarded["input"] == [reasoning]

    @pytest.mark.asyncio
    async def test_input_items_with_nothing_to_drop_pass_through_untouched(self):
        handler: Final = _make_streaming(authorized_model="gpt-5-pro")
        frame: Final = json.dumps(
            {
                "type": "response.create",
                "model": "gpt-5-pro",
                "input": [{"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA", "created_by": "user_1"}],
            }
        )

        assert await handler._mask_response_create(frame) is frame

    @pytest.mark.asyncio
    async def test_handler_applies_defaults_to_the_first_frame_sent_upstream(self):
        import asyncio
        from unittest.mock import AsyncMock, patch

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        class FakeBackend:
            def __init__(self):
                self.sent = []

            async def send(self, message):
                self.sent.append(message)

            async def recv(self, decode=False):
                raise RuntimeError("backend closed")

            async def close(self):
                pass

        backend = FakeBackend()

        class FakeConnect:
            def __init__(self, url, **kwargs):
                pass

            async def __aenter__(self):
                return backend

            async def __aexit__(self, *args):
                pass

        mock_config = MagicMock(spec=OpenAIResponsesAPIConfig)
        mock_config.supports_native_websocket.return_value = True
        mock_config.model_in_websocket_url.return_value = True
        mock_config.get_websocket_url.return_value = "wss://api.openai.com/v1/responses"
        mock_config.validate_environment.return_value = {}

        mock_logging = MagicMock()
        mock_logging.pre_call = MagicMock()
        mock_logging.dispatch_success_handlers = AsyncMock()
        mock_logging.copy_for_new_call.return_value = mock_logging

        client_ws = MagicMock()
        client_ws.receive_text = AsyncMock(side_effect=RuntimeError("client closed"))
        client_ws.send_text = AsyncMock()
        client_ws.close = AsyncMock()

        with patch("websockets.connect", FakeConnect):
            await BaseLLMHTTPHandler().async_responses_websocket(
                model="gpt-5-pro",
                websocket=client_ws,
                logging_obj=mock_logging,
                responses_api_provider_config=mock_config,
                api_key="sk-test",
                first_message=json.dumps({"type": "response.create", "model": "gpt-5-pro", "input": "Say hello"}),
                request_defaults=_deployment_defaults(),
            )
        await asyncio.sleep(0)

        assert [json.loads(frame) for frame in backend.sent] == [
            {
                "type": "response.create",
                "model": "gpt-5-pro",
                "input": "Say hello",
                "reasoning": {"effort": "high"},
                "service_tier": "priority",
                "provider_default": "configured",
            }
        ]

    @pytest.mark.asyncio
    async def test_aresponses_websocket_builds_defaults_from_deployment_kwargs(self, monkeypatch):
        import importlib
        from unittest.mock import AsyncMock

        responses_main = importlib.import_module("litellm.responses.main")

        stub = MagicMock()
        stub.async_responses_websocket = AsyncMock()
        monkeypatch.setattr(responses_main, "base_llm_http_handler", stub)

        await responses_main._aresponses_websocket.__wrapped__(
            model="openai/gpt-5-pro",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
            reasoning_effort="high",
            service_tier="priority",
            extra_body={"provider_default": "configured"},
        )

        request_defaults = stub.async_responses_websocket.call_args.kwargs["request_defaults"]
        assert dict(request_defaults.fill_missing) == {"reasoning": {"effort": "high"}, "service_tier": "priority"}
        assert dict(request_defaults.overrides) == {"provider_default": "configured"}

    @pytest.mark.asyncio
    async def test_aresponses_websocket_keeps_first_frame_routing_hints_out_of_the_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import importlib
        from unittest.mock import AsyncMock

        responses_main = importlib.import_module("litellm.responses.main")

        stub = MagicMock()
        stub.async_responses_websocket = AsyncMock()
        monkeypatch.setattr(responses_main, "base_llm_http_handler", stub)

        await responses_main._aresponses_websocket.__wrapped__(
            model="openai/gpt-5-pro",
            websocket=MagicMock(),
            api_key="sk-test",
            litellm_logging_obj=MagicMock(),
            reasoning_effort="high",
            input=[{"id": "encitem_abc", "type": "reasoning", "encrypted_content": "litellm_enc:abc"}],
            previous_response_id="resp_first_turn",
        )

        call_kwargs = stub.async_responses_websocket.call_args.kwargs
        assert dict(call_kwargs["request_defaults"].fill_missing) == {"reasoning": {"effort": "high"}}
        assert "input" not in call_kwargs
        assert "previous_response_id" not in call_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", (False, True), ids=("flat", "nested"))
    @pytest.mark.parametrize(
        "lite_key",
        (
            "ws_request_header_x_openai_internal_codex_responses_lite",
            "WS_REQUEST_HEADER_X_OPENAI_INTERNAL_CODEX_RESPONSES_LITE",
        ),
    )
    async def test_native_relay_drops_codex_s_responses_lite_marker_when_the_turn_goes_to_another_model(
        self, monkeypatch: pytest.MonkeyPatch, nested: bool, lite_key: str
    ) -> None:
        other_metadata: Final = {
            "x-codex-turn-metadata": "{}",
            "ws_request_header_traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
        }

        sent: Final = await _native_relay_client_metadata(
            monkeypatch,
            frame_models=("gpt-6.1-terra", "gpt-6.1-terra"),
            deployment_model="openai/gpt-5.5",
            client_metadata={**other_metadata, lite_key: "true"},
            nested=nested,
        )

        assert sent == [other_metadata, other_metadata]

    @pytest.mark.asyncio
    async def test_native_relay_keeps_codex_s_responses_lite_marker_for_the_model_the_frame_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client_metadata: Final = {
            "x-codex-turn-metadata": "{}",
            "ws_request_header_x_openai_internal_codex_responses_lite": "true",
        }

        sent: Final = await _native_relay_client_metadata(
            monkeypatch,
            frame_models=("gpt-6.3-astra", "gpt-6.3-astra"),
            deployment_model="openai/gpt-6.3-astra",
            client_metadata=client_metadata,
            nested=False,
        )

        assert sent == [client_metadata, client_metadata]

    @pytest.mark.asyncio
    async def test_native_relay_keeps_codex_s_responses_lite_marker_on_a_turn_that_switches_models(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        codex_metadata: Final = {"x-codex-turn-metadata": "{}"}
        client_metadata: Final = {
            **codex_metadata,
            "ws_request_header_x_openai_internal_codex_responses_lite": "true",
        }

        sent: Final = await _native_relay_client_metadata(
            monkeypatch,
            frame_models=("gpt-6.1-terra", "gpt-6.3-astra"),
            deployment_model="openai/gpt-5.5",
            client_metadata=client_metadata,
            nested=False,
        )

        assert sent == [codex_metadata, client_metadata]

    @pytest.mark.asyncio
    async def test_native_relay_drops_codex_s_responses_lite_marker_on_a_turn_that_names_no_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        codex_metadata: Final = {"x-codex-turn-metadata": "{}"}

        sent: Final = await _native_relay_client_metadata(
            monkeypatch,
            frame_models=("gpt-6.1-terra", None),
            deployment_model="openai/gpt-5.5",
            client_metadata={**codex_metadata, "ws_request_header_x_openai_internal_codex_responses_lite": "true"},
            nested=False,
        )

        assert sent == [codex_metadata, codex_metadata]


async def _native_relay_client_metadata(
    monkeypatch: pytest.MonkeyPatch,
    *,
    frame_models: tuple[str, str | None],
    deployment_model: str,
    client_metadata: Mapping[str, str],
    nested: bool,
) -> list[object]:
    from unittest.mock import patch

    from litellm import Router

    monkeypatch.setenv("LITELLM_RUST", "false")
    provider: Final = _ProviderResponsesSocket()

    def frame(model: str | None, word: str) -> str:
        request = {
            **({} if model is None else {"model": model}),
            "input": word,
            "client_metadata": dict(client_metadata),
        }
        return json.dumps(
            {"type": "response.create", "response": request} if nested else {"type": "response.create", **request}
        )

    router: Final = Router(
        model_list=[
            {
                "model_name": "codex-target",
                "litellm_params": {"model": deployment_model, "api_key": "<API_KEY>"},
                "model_info": {"id": "ws-dep"},
            }
        ]
    )
    first_model, second_model = frame_models

    with patch("websockets.connect", provider.connect):
        await router._aresponses_websocket(
            model="codex-target",
            websocket=_ClientSocket(frame(second_model, "two")),
            first_message=frame(first_model, "one"),
        )

    sent_requests: Final = [sent["response"] if nested else sent for sent in provider.sent]
    return [request["client_metadata"] for request in sent_requests]


class TestNativeWebSocketGuardrails:
    @pytest.mark.asyncio
    async def test_response_create_injects_authorized_model(self):
        import json
        from unittest.mock import MagicMock

        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        handler = ResponsesWebSocketStreaming(
            websocket=MagicMock(),
            backend_ws=MagicMock(),
            logging_obj=MagicMock(),
            authorized_model="authorized-deployment",
        )

        flat_message = await handler._mask_response_create(json.dumps({"type": "response.create", "input": "hi"}))
        nested_message = await handler._mask_response_create(
            json.dumps({"type": "response.create", "response": {"input": "hi"}})
        )

        assert json.loads(flat_message)["model"] == "authorized-deployment"
        assert json.loads(nested_message)["response"]["model"] == "authorized-deployment"

    @pytest.mark.asyncio
    async def test_completed_event_with_null_response_passes_through(self):
        from unittest.mock import MagicMock

        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        class Guardrail:
            def get_presidio_settings_from_request_data(self, request_data):
                return None

            def _unmask_pii_text(self, text, pii_tokens):
                return text

        event = '{"type":"response.completed","response":null}'
        guardrail = Guardrail()
        handler = ResponsesWebSocketStreaming(
            websocket=MagicMock(),
            backend_ws=MagicMock(),
            logging_obj=MagicMock(),
            request_data={"metadata": {"pii_tokens": {"<TOKEN_1>": "secret"}}},
            guardrail_callbacks=[guardrail],
            output_guardrail_callbacks=[guardrail],
        )

        assert handler._unmask_response_event(event) == event
        assert await handler._mask_response_completed(event) == event

    @pytest.mark.asyncio
    async def test_output_masking_suppresses_delta_without_calling_presidio(self):
        import json
        from unittest.mock import AsyncMock, MagicMock

        import websockets.exceptions

        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        class RecordingGuardrail:
            def __init__(self):
                self.check_pii_calls = []

            def get_presidio_settings_from_request_data(self, request_data):
                return None

            def _unmask_pii_text(self, text, pii_tokens):
                return text

            async def check_pii(self, text, output_parse_pii, presidio_config, request_data):
                self.check_pii_calls.append(text)
                return text

        class FakeBackendWS:
            def __init__(self, events):
                self._events = list(events)

            async def recv(self, decode=False):
                if self._events:
                    return self._events.pop(0)
                raise websockets.exceptions.ConnectionClosed(None, None)

        guardrail = RecordingGuardrail()
        client_ws = MagicMock()
        client_ws.send_text = AsyncMock()
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        delta_event = json.dumps({"type": "response.output_text.delta", "delta": "alice@example.com"})
        completed_event = json.dumps(
            {
                "type": "response.completed",
                "response": {"output": [{"content": [{"type": "output_text", "text": "alice@example.com"}]}]},
            }
        )

        handler = ResponsesWebSocketStreaming(
            websocket=client_ws,
            backend_ws=FakeBackendWS([delta_event, completed_event]),
            logging_obj=logging_obj,
            output_guardrail_callbacks=[guardrail],
        )

        await handler.backend_to_client()

        # The delta event must be suppressed without ever invoking Presidio,
        # so check_pii is called exactly once (for the completed event only).
        assert guardrail.check_pii_calls == ["alice@example.com"]
        client_ws.send_text.assert_called_once()
        sent_payload = client_ws.send_text.call_args[0][0]
        assert json.loads(sent_payload)["type"] == "response.completed"

    @pytest.mark.asyncio
    async def test_output_masking_suppresses_text_bearing_done_events(self):
        import json
        from unittest.mock import AsyncMock, MagicMock

        import websockets.exceptions

        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        class MaskingGuardrail:
            def __init__(self):
                self.check_pii_calls = []

            def get_presidio_settings_from_request_data(self, request_data):
                return None

            def _unmask_pii_text(self, text, pii_tokens):
                return text

            async def check_pii(self, text, output_parse_pii, presidio_config, request_data):
                self.check_pii_calls.append(text)
                return text.replace("alice@example.com", "<EMAIL_ADDRESS>")

        class FakeBackendWS:
            def __init__(self, events):
                self._events = list(events)

            async def recv(self, decode=False):
                if self._events:
                    return self._events.pop(0)
                raise websockets.exceptions.ConnectionClosed(None, None)

        guardrail = MaskingGuardrail()
        client_ws = MagicMock()
        client_ws.send_text = AsyncMock()
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        done_events = [
            json.dumps({"type": "response.output_text.done", "text": "alice@example.com"}),
            json.dumps({"type": "response.refusal.done", "refusal": "alice@example.com"}),
            json.dumps(
                {
                    "type": "response.content_part.done",
                    "part": {"type": "output_text", "text": "alice@example.com"},
                }
            ),
            json.dumps(
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "alice@example.com"}],
                    },
                }
            ),
        ]
        completed_event = json.dumps(
            {
                "type": "response.completed",
                "response": {"output": [{"content": [{"type": "output_text", "text": "alice@example.com"}]}]},
            }
        )

        handler = ResponsesWebSocketStreaming(
            websocket=client_ws,
            backend_ws=FakeBackendWS(done_events + [completed_event]),
            logging_obj=logging_obj,
            output_guardrail_callbacks=[guardrail],
        )

        await handler.backend_to_client()

        # Text-bearing done events carry the full output before response.completed
        # arrives; they must be suppressed so unmasked PII never reaches the
        # client, and Presidio is only invoked for response.completed.
        assert guardrail.check_pii_calls == ["alice@example.com"]
        client_ws.send_text.assert_called_once()
        sent_payload = client_ws.send_text.call_args[0][0]
        assert json.loads(sent_payload)["type"] == "response.completed"
        assert "alice@example.com" not in sent_payload
        assert "<EMAIL_ADDRESS>" in sent_payload


class _FakeWSGuardrail:
    """Presidio-like guardrail double for the WebSocket masking hooks.

    ``check_pii`` replaces each known PII string with its token. When
    ``output_parse_pii`` is True (input masking) the token->original map is
    persisted into ``request_data["metadata"]["pii_tokens"]`` so the response
    path can reverse it. ``_unmask_pii_text`` performs that reversal.
    """

    def __init__(self, mask_map=None):
        self.mask_map = mask_map or {"alice@example.com": "<EMAIL_ADDRESS_1>"}
        self.output_parse_pii = True
        self.apply_to_output = True

    def get_presidio_settings_from_request_data(self, request_data):
        return None

    async def check_pii(self, text, output_parse_pii, presidio_config, request_data):
        masked = text
        tokens = {}
        for original, token in self.mask_map.items():
            if original in masked:
                masked = masked.replace(original, token)
                tokens[token] = original
        if output_parse_pii and tokens:
            metadata = request_data.setdefault("metadata", {})
            metadata.setdefault("pii_tokens", {}).update(tokens)
        return masked

    def _unmask_pii_text(self, text, pii_tokens):
        for token, original in pii_tokens.items():
            text = text.replace(token, original)
        return text


def _make_streaming(**kwargs):
    from unittest.mock import MagicMock

    from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

    kwargs.setdefault("websocket", MagicMock())
    kwargs.setdefault("backend_ws", MagicMock())
    kwargs.setdefault("logging_obj", MagicMock())
    return ResponsesWebSocketStreaming(**kwargs)


class TestNativeWebSocketGuardrailMasking:
    """Exercises the input/output PII masking hooks on ResponsesWebSocketStreaming."""

    @pytest.mark.asyncio
    async def test_a_reply_to_a_frame_the_guard_masked_is_unmasked_with_the_guard_s_tokens(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.responses.streaming_iterator import GuardedResponsesWsFrame

        guardrail = _FakeWSGuardrail()

        async def guard(frame: str) -> GuardedResponsesWsFrame:
            masked = await guardrail.check_pii(json.loads(frame)["input"], True, None, walk := {})
            return GuardedResponsesWsFrame(
                frame=json.dumps({"type": "response.create", "input": masked}),
                pii_tokens=walk["metadata"]["pii_tokens"],
            )

        backend_ws = MagicMock()
        backend_ws.send = AsyncMock()
        handler = _make_streaming(
            backend_ws=backend_ws, request_data={}, guardrail_callbacks=[guardrail], frame_guard=guard
        )
        handler.logging_obj.copy_for_new_call.return_value = handler.logging_obj

        await handler._forward_guarded_frame(
            json.dumps({"type": "response.create", "input": "email alice@example.com"})
        )

        assert json.loads(backend_ws.send.await_args.args[0])["input"] == "email <EMAIL_ADDRESS_1>"
        reply = json.dumps({"type": "response.output_text.delta", "delta": "Sent to <EMAIL_ADDRESS_1>"})
        assert json.loads(handler._unmask_response_event(reply))["delta"] == "Sent to alice@example.com"

    @pytest.mark.asyncio
    async def test_mask_response_create_flat_string_input(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(
            request_data={},
            guardrail_callbacks=[guardrail],
            authorized_model="auth-model",
        )

        masked = await handler._mask_response_create(
            json.dumps({"type": "response.create", "input": "email alice@example.com now"})
        )
        obj = json.loads(masked)

        assert obj["model"] == "auth-model"
        assert obj["input"] == "email <EMAIL_ADDRESS_1> now"
        assert handler.request_data["metadata"]["pii_tokens"] == {"<EMAIL_ADDRESS_1>": "alice@example.com"}

    @pytest.mark.asyncio
    async def test_mask_response_create_list_content_string(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": "ping alice@example.com",
                        }
                    ],
                }
            )
        )
        obj = json.loads(masked)

        assert obj["input"][0]["content"] == "ping <EMAIL_ADDRESS_1>"

    @pytest.mark.asyncio
    async def test_mask_response_create_input_text_blocks(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "alice@example.com"},
                                {"type": "input_image", "image_url": "http://x"},
                            ],
                        }
                    ],
                }
            )
        )
        obj = json.loads(masked)
        blocks = obj["input"][0]["content"]

        assert blocks[0]["text"] == "<EMAIL_ADDRESS_1>"
        assert blocks[1]["image_url"] == "http://x"

    @pytest.mark.asyncio
    async def test_mask_response_create_function_call_output_string(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": "tool returned alice@example.com",
                        }
                    ],
                }
            )
        )
        obj = json.loads(masked)

        assert obj["input"][0]["output"] == "tool returned <EMAIL_ADDRESS_1>"
        assert handler.request_data["metadata"]["pii_tokens"] == {"<EMAIL_ADDRESS_1>": "alice@example.com"}

    @pytest.mark.asyncio
    async def test_mask_response_create_function_call_output_blocks(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": [
                                {"type": "output_text", "text": "alice@example.com"},
                                {"type": "input_image", "image_url": "http://x"},
                            ],
                        }
                    ],
                }
            )
        )
        obj = json.loads(masked)
        blocks = obj["input"][0]["output"]

        assert blocks[0]["text"] == "<EMAIL_ADDRESS_1>"
        assert blocks[1]["image_url"] == "http://x"

    @pytest.mark.asyncio
    async def test_mask_response_create_nested_shape(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(
            request_data={},
            guardrail_callbacks=[guardrail],
            authorized_model="auth-model",
        )

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "response": {"input": "alice@example.com", "model": "spoofed"},
                }
            )
        )
        obj = json.loads(masked)

        assert obj["response"]["model"] == "auth-model"
        assert obj["response"]["input"] == "<EMAIL_ADDRESS_1>"

    @pytest.mark.asyncio
    async def test_mask_response_create_flat_instructions(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "input": "hi",
                    "instructions": "reply to alice@example.com",
                }
            )
        )
        obj = json.loads(masked)

        assert obj["instructions"] == "reply to <EMAIL_ADDRESS_1>"
        assert handler.request_data["metadata"]["pii_tokens"] == {"<EMAIL_ADDRESS_1>": "alice@example.com"}

    @pytest.mark.asyncio
    async def test_mask_response_create_nested_instructions(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "response": {
                        "input": "hi",
                        "instructions": "email alice@example.com",
                    },
                }
            )
        )
        obj = json.loads(masked)

        assert obj["response"]["instructions"] == "email <EMAIL_ADDRESS_1>"
        assert handler.request_data["metadata"]["pii_tokens"] == {"<EMAIL_ADDRESS_1>": "alice@example.com"}

    @pytest.mark.asyncio
    async def test_mask_response_create_non_create_unchanged(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(
            request_data={},
            guardrail_callbacks=[guardrail],
            authorized_model="auth-model",
        )

        message = json.dumps({"type": "response.cancel", "input": "alice@example.com"})
        assert await handler._mask_response_create(message) == message

    @pytest.mark.asyncio
    async def test_mask_response_create_invalid_json_unchanged(self):
        handler = _make_streaming(request_data={}, guardrail_callbacks=[_FakeWSGuardrail()])
        assert await handler._mask_response_create("not json {{{") == "not json {{{"

    @pytest.mark.asyncio
    async def test_mask_response_create_model_only_without_guardrails(self):
        handler = _make_streaming(request_data={}, authorized_model="auth-model")

        masked = await handler._mask_response_create(
            json.dumps({"type": "response.create", "input": "alice@example.com"})
        )
        obj = json.loads(masked)

        assert obj["model"] == "auth-model"
        assert obj["input"] == "alice@example.com"

    @pytest.mark.asyncio
    async def test_mask_response_create_no_op_without_model_or_guardrails(self):
        handler = _make_streaming(request_data={})
        message = json.dumps({"type": "response.create", "input": "alice@example.com"})
        assert await handler._mask_response_create(message) == message

    @pytest.mark.asyncio
    async def test_mask_response_create_list_with_non_dict_item(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])

        masked = await handler._mask_response_create(
            json.dumps(
                {
                    "type": "response.create",
                    "input": [
                        "not-a-dict",
                        {
                            "type": "message",
                            "role": "user",
                            "content": "alice@example.com",
                        },
                    ],
                }
            )
        )
        obj = json.loads(masked)
        assert obj["input"][0] == "not-a-dict"
        assert obj["input"][1]["content"] == "<EMAIL_ADDRESS_1>"

    def test_enforce_authorized_model_no_authorized_model(self):
        handler = _make_streaming(request_data={})
        assert handler._enforce_authorized_model({"model": "anything"}) is False

    def test_enforce_authorized_model_nested_with_top_level_model(self):
        handler = _make_streaming(request_data={}, authorized_model="auth-model")
        msg = {"response": {"model": "spoofed"}, "model": "also-spoofed"}
        assert handler._enforce_authorized_model(msg) is True
        assert msg["response"]["model"] == "auth-model"
        assert msg["model"] == "auth-model"

    @pytest.mark.parametrize("event_type", ["response.completed", "response.incomplete"])
    @pytest.mark.asyncio
    async def test_unmask_response_event_completed(self, event_type):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "alice@example.com"}}},
            guardrail_callbacks=[guardrail],
        )

        event = json.dumps(
            {
                "type": event_type,
                "response": {"output": [{"content": [{"type": "output_text", "text": "to <EMAIL_ADDRESS_1>"}]}]},
            }
        )
        unmasked = json.loads(handler._unmask_response_event(event))
        assert unmasked["response"]["output"][0]["content"][0]["text"] == "to alice@example.com"

    @pytest.mark.asyncio
    async def test_unmask_response_event_delta(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "alice@example.com"}}},
            guardrail_callbacks=[guardrail],
        )

        event = json.dumps({"type": "response.output_text.delta", "delta": "<EMAIL_ADDRESS_1>"})
        unmasked = json.loads(handler._unmask_response_event(event))
        assert unmasked["delta"] == "alice@example.com"

    def test_unmask_response_event_no_tokens_unchanged(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, guardrail_callbacks=[guardrail])
        event = json.dumps({"type": "response.output_text.delta", "delta": "<EMAIL_ADDRESS_1>"})
        assert handler._unmask_response_event(event) == event

    def test_unmask_response_event_no_guardrails_unchanged(self):
        handler = _make_streaming(request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "x"}}})
        event = json.dumps({"type": "response.completed", "response": {}})
        assert handler._unmask_response_event(event) == event

    def test_unmask_response_event_invalid_json_unchanged(self):
        handler = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "x"}}},
            guardrail_callbacks=[_FakeWSGuardrail()],
        )
        assert handler._unmask_response_event("not json {{{") == "not json {{{"

    def test_unmask_response_event_non_dict_response_unchanged(self):
        handler = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "x"}}},
            guardrail_callbacks=[_FakeWSGuardrail()],
        )
        event = json.dumps({"type": "response.completed", "response": ["bad-shape"]})
        assert handler._unmask_response_event(event) == event

    def test_unmask_response_event_malformed_output_items_unchanged(self):
        handler = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "alice@example.com"}}},
            guardrail_callbacks=[_FakeWSGuardrail()],
        )
        event = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        "not-a-dict",
                        {"content": "not-a-list"},
                        {"content": ["not-a-dict-block"]},
                    ]
                },
            }
        )
        assert handler._unmask_response_event(event) == event

    def test_unmask_response_event_other_event_type_unchanged(self):
        handler = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "x"}}},
            guardrail_callbacks=[_FakeWSGuardrail()],
        )
        event = json.dumps({"type": "response.in_progress", "delta": "<EMAIL_ADDRESS_1>"})
        assert handler._unmask_response_event(event) == event

    @pytest.mark.asyncio
    async def test_mask_response_completed_event(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[guardrail])

        event = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "contact alice@example.com",
                                }
                            ]
                        }
                    ]
                },
            }
        )
        masked = json.loads(await handler._mask_response_completed(event))
        assert masked["response"]["output"][0]["content"][0]["text"] == "contact <EMAIL_ADDRESS_1>"

    @pytest.mark.asyncio
    async def test_mask_response_completed_masks_a_refusal_part(self):
        handler: Final = _make_streaming(request_data={}, output_guardrail_callbacks=[_FakeWSGuardrail()])
        event: Final = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "content": [
                                {
                                    "type": "refusal",
                                    "refusal": "no help for alice@example.com",
                                }
                            ]
                        }
                    ]
                },
            }
        )

        masked: Final = json.loads(await handler._mask_response_completed(event))

        assert masked["response"]["output"][0]["content"][0]["refusal"] == "no help for <EMAIL_ADDRESS_1>"

    @pytest.mark.asyncio
    async def test_unmask_response_event_restores_a_refusal_part(self):
        handler: Final = _make_streaming(
            request_data={"metadata": {"pii_tokens": {"<EMAIL_ADDRESS_1>": "alice@example.com"}}},
            guardrail_callbacks=[_FakeWSGuardrail()],
        )
        event: Final = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "content": [
                                {
                                    "type": "refusal",
                                    "refusal": "no help for <EMAIL_ADDRESS_1>",
                                }
                            ]
                        }
                    ]
                },
            }
        )

        unmasked: Final = json.loads(handler._unmask_response_event(event))

        assert unmasked["response"]["output"][0]["content"][0]["refusal"] == "no help for alice@example.com"

    @pytest.mark.asyncio
    async def test_mask_response_completed_masks_function_call_arguments(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[guardrail])

        event = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "type": "function_call",
                            "name": "send_email",
                            "arguments": '{"to": "alice@example.com"}',
                        }
                    ]
                },
            }
        )
        masked = json.loads(await handler._mask_response_completed(event))
        assert masked["response"]["output"][0]["arguments"] == '{"to": "<EMAIL_ADDRESS_1>"}'

    @pytest.mark.asyncio
    async def test_mask_response_completed_masks_reasoning_summary(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[guardrail])

        event = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "type": "reasoning",
                            "summary": [
                                {
                                    "type": "summary_text",
                                    "text": "user is alice@example.com",
                                }
                            ],
                        }
                    ]
                },
            }
        )
        masked = json.loads(await handler._mask_response_completed(event))
        assert masked["response"]["output"][0]["summary"][0]["text"] == "user is <EMAIL_ADDRESS_1>"

    @pytest.mark.asyncio
    async def test_mask_response_completed_delta_unchanged(self):
        guardrail = _FakeWSGuardrail()
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[guardrail])

        event = json.dumps({"type": "response.output_text.delta", "delta": "alice@example.com"})
        assert await handler._mask_response_completed(event) == event

    @pytest.mark.asyncio
    async def test_mask_response_completed_no_guardrails_unchanged(self):
        handler = _make_streaming(request_data={})
        event = json.dumps({"type": "response.output_text.delta", "delta": "alice@example.com"})
        assert await handler._mask_response_completed(event) == event

    @pytest.mark.asyncio
    async def test_mask_response_completed_invalid_json_unchanged(self):
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[_FakeWSGuardrail()])
        assert await handler._mask_response_completed("not json {{{") == "not json {{{"

    @pytest.mark.asyncio
    async def test_mask_response_completed_malformed_unchanged(self):
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[_FakeWSGuardrail()])
        event = json.dumps(
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        "not-a-dict",
                        {"content": "not-a-list"},
                        {"content": ["not-a-dict-block"]},
                    ]
                },
            }
        )
        assert await handler._mask_response_completed(event) == event

    @pytest.mark.asyncio
    async def test_mask_response_completed_non_dict_response_unchanged(self):
        handler = _make_streaming(request_data={}, output_guardrail_callbacks=[_FakeWSGuardrail()])
        event = json.dumps({"type": "response.completed", "response": ["bad"]})
        assert await handler._mask_response_completed(event) == event

    @pytest.mark.asyncio
    async def test_client_to_backend_masks_and_enforces_model(self):
        from unittest.mock import AsyncMock

        guardrail = _FakeWSGuardrail()
        backend_ws = MagicMock()
        backend_ws.send = AsyncMock()
        websocket = MagicMock()
        websocket.receive_text = AsyncMock(
            side_effect=[
                json.dumps({"type": "response.create", "input": "ping alice@example.com"}),
                Exception("stop"),
            ]
        )

        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={},
            first_message=json.dumps({"type": "response.create", "input": "alice@example.com"}),
            guardrail_callbacks=[guardrail],
            authorized_model="auth-model",
        )

        await handler.client_to_backend()

        assert backend_ws.send.await_count == 2
        first_sent = json.loads(backend_ws.send.await_args_list[0][0][0])
        assert first_sent["model"] == "auth-model"
        assert first_sent["input"] == "<EMAIL_ADDRESS_1>"
        second_sent = json.loads(backend_ws.send.await_args_list[1][0][0])
        assert second_sent["model"] == "auth-model"
        assert second_sent["input"] == "ping <EMAIL_ADDRESS_1>"
        assert handler.request_data["metadata"]["pii_tokens"] == {"<EMAIL_ADDRESS_1>": "alice@example.com"}

    @pytest.mark.parametrize("terminal_type", ["response.completed", "response.incomplete"])
    @pytest.mark.asyncio
    async def test_backend_to_client_suppresses_deltas_and_masks_the_terminal_event(self, terminal_type):
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        guardrail = _FakeWSGuardrail()
        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps({"type": "response.output_text.delta", "delta": "alice@example.com"}),
                json.dumps(
                    {
                        "type": terminal_type,
                        "response": {
                            "output": [
                                {
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "contact alice@example.com",
                                        }
                                    ]
                                }
                            ]
                        },
                    }
                ),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            output_guardrail_callbacks=[guardrail],
        )

        await handler.backend_to_client()

        websocket.send_text.assert_awaited_once()
        forwarded = json.loads(websocket.send_text.await_args[0][0])
        assert forwarded["type"] == terminal_type
        assert forwarded["response"]["output"][0]["content"][0]["text"] == "contact <EMAIL_ADDRESS_1>"

    @pytest.mark.asyncio
    async def test_backend_to_client_suppresses_function_call_arguments_done(self):
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        guardrail = _FakeWSGuardrail()
        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps(
                    {
                        "type": "response.function_call_arguments.done",
                        "arguments": '{"to": "alice@example.com"}',
                    }
                ),
                json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "output": [
                                {
                                    "type": "function_call",
                                    "name": "send_email",
                                    "arguments": '{"to": "alice@example.com"}',
                                }
                            ]
                        },
                    }
                ),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            output_guardrail_callbacks=[guardrail],
        )

        await handler.backend_to_client()

        # The unmasked function-call arguments must never reach the client; only
        # the masked response.completed is forwarded.
        websocket.send_text.assert_awaited_once()
        sent_payload = websocket.send_text.await_args[0][0]
        forwarded = json.loads(sent_payload)
        assert forwarded["type"] == "response.completed"
        assert forwarded["response"]["output"][0]["arguments"] == '{"to": "<EMAIL_ADDRESS_1>"}'
        assert "alice@example.com" not in sent_payload

    @pytest.mark.asyncio
    async def test_backend_to_client_suppresses_reasoning_summary_text_done(self):
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        guardrail = _FakeWSGuardrail()
        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps(
                    {
                        "type": "response.reasoning_summary_text.done",
                        "text": "contact alice@example.com",
                    }
                ),
                json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "output": [
                                {
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "done",
                                        }
                                    ]
                                }
                            ]
                        },
                    }
                ),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            output_guardrail_callbacks=[guardrail],
        )

        await handler.backend_to_client()

        # The reasoning-summary done event carries the full reasoning text before
        # response.completed arrives; it must be suppressed so unmasked PII never
        # reaches the client.
        websocket.send_text.assert_awaited_once()
        sent_payload = websocket.send_text.await_args[0][0]
        assert json.loads(sent_payload)["type"] == "response.completed"
        assert "alice@example.com" not in sent_payload

    @pytest.mark.asyncio
    async def test_backend_to_client_suppresses_reasoning_summary_part_done(self):
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        guardrail = _FakeWSGuardrail()
        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps(
                    {
                        "type": "response.reasoning_summary_part.done",
                        "part": {
                            "type": "summary_text",
                            "text": "user is alice@example.com",
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "output": [
                                {
                                    "type": "reasoning",
                                    "summary": [
                                        {
                                            "type": "summary_text",
                                            "text": "user is alice@example.com",
                                        }
                                    ],
                                }
                            ]
                        },
                    }
                ),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj

        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            output_guardrail_callbacks=[guardrail],
        )

        await handler.backend_to_client()

        # The reasoning-summary part-done event carries the full reasoning text
        # before response.completed arrives; it must be suppressed, and the
        # reasoning summary in response.completed must itself be masked.
        websocket.send_text.assert_awaited_once()
        sent_payload = websocket.send_text.await_args[0][0]
        forwarded = json.loads(sent_payload)
        assert forwarded["type"] == "response.completed"
        assert forwarded["response"]["output"][0]["summary"][0]["text"] == "user is <EMAIL_ADDRESS_1>"
        assert "alice@example.com" not in sent_payload


class TestWebSocketChunkTypes:
    """Test handling of different chunk types from streaming responses"""

    def test_serialize_function_call_chunk(self):
        """Test serialization of function call chunks"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.function_call.added",
            "response_id": "resp_123",
            "item_id": "call_456",
            "output_index": 0,
            "call_id": "call_456",
            "name": "get_weather",
            "arguments": "",
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.function_call.added" in serialized
        assert "get_weather" in serialized

    def test_serialize_function_call_arguments_delta(self):
        """Test serialization of function call arguments delta"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.function_call_arguments.delta",
            "response_id": "resp_123",
            "item_id": "call_456",
            "output_index": 0,
            "call_id": "call_456",
            "delta": '{"location"',
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.function_call_arguments.delta" in serialized
        assert "location" in serialized

    def test_serialize_function_call_arguments_done(self):
        """Test serialization of function call arguments done"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.function_call_arguments.done",
            "response_id": "resp_123",
            "item_id": "call_456",
            "output_index": 0,
            "call_id": "call_456",
            "arguments": '{"location": "Paris"}',
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.function_call_arguments.done" in serialized
        assert "Paris" in serialized

    def test_serialize_reasoning_content_delta(self):
        """Test serialization of reasoning content delta"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.reasoning_content.delta",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "content_index": 0,
            "delta": "Thinking step 1...",
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.reasoning_content.delta" in serialized
        assert "Thinking step 1" in serialized

    def test_serialize_reasoning_content_done(self):
        """Test serialization of reasoning content done"""
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        chunk = {
            "type": "response.reasoning_content.done",
            "response_id": "resp_123",
            "item_id": "msg_456",
            "output_index": 0,
            "content_index": 0,
            "reasoning_content": "Complete reasoning...",
        }

        serialized = ManagedResponsesWebSocketHandler._serialize_chunk(chunk)
        assert serialized is not None
        assert "response.reasoning_content.done" in serialized
        assert "Complete reasoning" in serialized


class TestResponsesWebSocketCredentials:
    @staticmethod
    async def _upstream_handshake_headers(**call_kwargs: object) -> Mapping[str, str]:
        from asyncio import Future, get_running_loop
        from types import TracebackType
        from unittest.mock import AsyncMock, patch

        from litellm.responses import main as responses_main

        captured_headers: Final[Future[Mapping[str, str]]] = get_running_loop().create_future()

        class FakeConnect:
            def __init__(
                self,
                _url: str,
                *,
                additional_headers: Mapping[str, str],
                **_kwargs: object,
            ) -> None:
                captured_headers.set_result(dict(additional_headers))

            async def __aenter__(self) -> None:
                raise RuntimeError("stop at upstream handshake")

            async def __aexit__(
                self,
                _exc_type: type[BaseException] | None,
                _exc: BaseException | None,
                _tb: TracebackType | None,
            ) -> None:
                return None

        websocket: Final = MagicMock()
        websocket.close = AsyncMock()
        with patch("websockets.connect", FakeConnect):
            await responses_main._aresponses_websocket.__wrapped__(
                websocket=websocket,
                litellm_logging_obj=MagicMock(),
                **call_kwargs,
            )

        assert captured_headers.done(), "the request never reached the native upstream websocket"
        return captured_headers.result()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "api_base,explicit_key,global_key,expected_key",
        [
            ("https://upstream.invalid/v1", "deployment-key", None, "deployment-key"),
            ("https://upstream.invalid/v1", "deployment-key", "global-key", "deployment-key"),
            ("https://upstream.invalid/v1", None, "global-key", "global-key"),
        ],
    )
    async def test_openai_websocket_authorization(
        self,
        monkeypatch: pytest.MonkeyPatch,
        api_base: str,
        explicit_key: str | None,
        global_key: str | None,
        expected_key: str,
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "api_key", global_key)
        monkeypatch.setattr(litellm, "openai_key", None)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("LITELLM_RUST", "false")

        headers: Final = await self._upstream_handshake_headers(
            model="gpt-6-astra",
            custom_llm_provider="openai",
            api_key=explicit_key,
            api_base=api_base,
        )

        assert headers["Authorization"] == f"Bearer {expected_key}"

    @pytest.mark.asyncio
    async def test_azure_websocket_without_its_own_key_never_gets_the_openai_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "api_key", None)
        monkeypatch.setattr(litellm, "openai_key", None)
        monkeypatch.setattr(litellm, "azure_key", None)
        monkeypatch.setenv("OPENAI_API_KEY", "openai-global-key")
        monkeypatch.setenv("AZURE_API_KEY", "azure-env-key")
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("LITELLM_RUST", "false")

        headers: Final = await self._upstream_handshake_headers(
            model="gpt-6-astra",
            custom_llm_provider="azure",
            api_base="https://resource.openai.azure.com",
        )

        assert headers["api-key"] == "azure-env-key"
        assert "openai-global-key" not in " ".join(headers.values())

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "custom_llm_provider,api_base,deployment_key,expected_key",
        [
            (None, "https://api.deepseek.com/v1", "deployment-key", "deployment-key"),
            ("openai", "https://api.deepseek.com/v1", "deployment-key", "deployment-key"),
            ("openai", "https://api.deepseek.com/v1", None, "deepseek-env-key"),
            ("openai", "https://api.mistral.ai/v1", "deployment-key", "deployment-key"),
        ],
    )
    async def test_deployment_on_a_known_provider_host_completes_through_that_provider(
        self,
        monkeypatch: pytest.MonkeyPatch,
        custom_llm_provider: str | None,
        api_base: str,
        deployment_key: str | None,
        expected_key: str,
    ) -> None:
        from unittest.mock import AsyncMock, patch

        import httpx
        import respx

        import litellm
        from litellm.responses import main as responses_main

        chunks: Final = (
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        )
        stream: Final = "".join(
            f"data: {json.dumps({'id': 'chatcmpl-1', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'astra-chat', **chunk})}\n\n"
            for chunk in chunks
        )

        def refuse_native_socket(*_args: object, **_kwargs: object) -> None:
            raise ConnectionRefusedError("this host has no Responses WebSocket")

        monkeypatch.setattr(litellm, "api_key", None)
        monkeypatch.setattr(litellm, "openai_key", None)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-env-key")
        monkeypatch.setenv("MISTRAL_API_KEY", "mistral-env-key")
        monkeypatch.setenv("LITELLM_RUST", "false")
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.close = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=RuntimeError("client closed"))

        with respx.mock(assert_all_called=False) as upstream, patch("websockets.connect", refuse_native_socket):
            chat_completions: Final = upstream.post(f"{api_base}/chat/completions").mock(
                return_value=httpx.Response(
                    200, text=stream + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
                )
            )
            await responses_main._aresponses_websocket.__wrapped__(
                model="astra-chat",
                custom_llm_provider=custom_llm_provider,
                api_base=api_base,
                api_key=deployment_key,
                first_message=json.dumps({"type": "response.create", "model": "astra-chat", "input": "Reply OK"}),
                websocket=websocket,
                litellm_logging_obj=MagicMock(),
            )

        sent_types: Final = [json.loads(call.args[0]).get("type") for call in websocket.send_text.await_args_list]
        assert chat_completions.called, (
            f"the request never reached {api_base}/chat/completions, client saw {sent_types}"
        )
        assert chat_completions.calls.last.request.headers["Authorization"] == f"Bearer {expected_key}"
        assert "response.completed" in sent_types


class TestNativeWebSocketUrlConstruction:
    """Test that native WebSocket URLs include the model query parameter.

    These tests mock websockets.connect so they exercise the actual URL-building
    code inside BaseLLMHTTPHandler.async_responses_websocket rather than
    reimplementing the logic themselves.
    """

    @pytest.mark.asyncio
    async def test_openai_ws_url_includes_model(self):
        """Handler must pass ?model= in the URL to the backend WebSocket."""
        from unittest.mock import AsyncMock, MagicMock, patch

        captured_urls = []

        class FakeConnect:
            def __init__(self, url, **kwargs):
                captured_urls.append(url)

            async def __aenter__(self):
                raise Exception("stop")

            async def __aexit__(self, *args):
                pass

        mock_config = MagicMock(spec=OpenAIResponsesAPIConfig)
        mock_config.supports_native_websocket.return_value = True
        mock_config.get_websocket_url.return_value = "wss://api.openai.com/v1/responses"
        mock_config.validate_environment.return_value = {}

        mock_logging = MagicMock()
        mock_logging.pre_call = MagicMock()

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        handler = BaseLLMHTTPHandler()

        mock_ws = MagicMock()
        mock_ws.close = AsyncMock()

        with patch("websockets.connect", FakeConnect):
            await handler.async_responses_websocket(
                model="gpt-4o-mini",
                websocket=mock_ws,
                logging_obj=mock_logging,
                responses_api_provider_config=mock_config,
                api_key="sk-test",
            )

        assert len(captured_urls) == 1
        from urllib.parse import parse_qs, urlparse

        qs = parse_qs(urlparse(captured_urls[0]).query)
        assert qs.get("model") == ["gpt-4o-mini"], f"Expected model in URL, got: {captured_urls[0]}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("api_base", "sends_tls_settings"),
        [("http://127.0.0.1:8000/v1", False), ("https://api.openai.com/v1", True)],
    )
    async def test_backend_socket_gets_tls_settings_only_for_a_tls_api_base(
        self, api_base: str, sends_tls_settings: bool
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        backend_connect: Final = MagicMock(side_effect=Exception("stop"))
        client_ws: Final = MagicMock(close=AsyncMock())

        with patch("websockets.connect", backend_connect):
            await BaseLLMHTTPHandler().async_responses_websocket(
                model="gpt-4o-mini",
                websocket=client_ws,
                logging_obj=MagicMock(),
                responses_api_provider_config=OpenAIResponsesAPIConfig(),
                api_base=api_base,
                api_key="sk-test",
            )

        assert backend_connect.call_count == 1, backend_connect.call_args_list
        ssl_setting: Final = backend_connect.call_args.kwargs["ssl"]
        assert (ssl_setting is not None) is sends_tls_settings, (
            f"websockets rejects any ssl value on a ws:// URL, got ssl={ssl_setting!r} for {api_base}"
        )

    @pytest.mark.asyncio
    async def test_ws_url_preserves_existing_params_and_adds_model(self):
        """When api_base already has query params, model is added alongside them."""
        from unittest.mock import AsyncMock, MagicMock, patch

        captured_urls = []

        class FakeConnect:
            def __init__(self, url, **kwargs):
                captured_urls.append(url)

            async def __aenter__(self):
                raise Exception("stop")

            async def __aexit__(self, *args):
                pass

        mock_config = MagicMock(spec=OpenAIResponsesAPIConfig)
        mock_config.supports_native_websocket.return_value = True
        mock_config.get_websocket_url.return_value = "wss://custom.example.com/v1/responses?api-version=2024-05-01"
        mock_config.validate_environment.return_value = {}

        mock_logging = MagicMock()
        mock_logging.pre_call = MagicMock()

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        handler = BaseLLMHTTPHandler()
        mock_ws = MagicMock()
        mock_ws.close = AsyncMock()

        with patch("websockets.connect", FakeConnect):
            await handler.async_responses_websocket(
                model="gpt-4o",
                websocket=mock_ws,
                logging_obj=mock_logging,
                responses_api_provider_config=mock_config,
                api_key="sk-test",
            )

        assert len(captured_urls) == 1
        from urllib.parse import parse_qs, urlparse

        qs = parse_qs(urlparse(captured_urls[0]).query)
        assert qs.get("model") == ["gpt-4o"], f"model missing from URL: {captured_urls[0]}"
        assert qs.get("api-version") == ["2024-05-01"], f"existing param lost: {captured_urls[0]}"

    @pytest.mark.asyncio
    async def test_ws_passes_litellm_params_to_get_websocket_url(self):
        """Deployment api_version must reach get_websocket_url (Azure WS URL)."""
        from unittest.mock import AsyncMock, MagicMock, patch

        mock_config = MagicMock(spec=OpenAIResponsesAPIConfig)
        mock_config.supports_native_websocket.return_value = True
        mock_config.get_websocket_url.return_value = "wss://example.openai.azure.com/openai/v1/responses"
        mock_config.validate_environment.return_value = {}

        mock_logging = MagicMock()
        mock_logging.pre_call = MagicMock()

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

        handler = BaseLLMHTTPHandler()
        mock_ws = MagicMock()
        mock_ws.close = AsyncMock()

        class FakeConnect:
            def __init__(self, url, **kwargs):
                pass

            async def __aenter__(self):
                raise Exception("stop")

            async def __aexit__(self, *args):
                pass

        with patch("websockets.connect", FakeConnect):
            await handler.async_responses_websocket(
                model="gpt-5.3-codex",
                websocket=mock_ws,
                logging_obj=mock_logging,
                responses_api_provider_config=mock_config,
                api_key="sk-test",
                api_base="https://example.openai.azure.com",
                api_version="2025-04-01-preview",
            )

        mock_config.get_websocket_url.assert_called_once()
        _, call_kwargs = mock_config.get_websocket_url.call_args
        assert call_kwargs["litellm_params"]["api_version"] == "2025-04-01-preview"


_AFFINITY_METADATA = {
    "model_info": {"id": "dep-1"},
    "encrypted_content_affinity_enabled": True,
}


def _wrapped_reasoning_item():
    from litellm.responses.utils import ResponsesAPIRequestUtils

    return {
        "type": "reasoning",
        "id": ResponsesAPIRequestUtils._build_encrypted_item_id("dep-1", "rs_orig"),
        "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAA-blob", "dep-1"),
        "summary": [],
    }


class TestNativeWebSocketEncryptedContentAffinity:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [False, True])
    async def test_client_to_backend_restores_wrapped_ids(self, nested: bool):
        from unittest.mock import AsyncMock

        from litellm.responses.utils import ResponsesAPIRequestUtils

        wrapped_previous = ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id="dep-1", response_id="resp_orig"
        )
        payload = {
            "input": [_wrapped_reasoning_item(), {"type": "message", "role": "user", "content": "hi"}],
            "previous_response_id": wrapped_previous,
        }
        frame = {"type": "response.create", "response": payload} if nested else {"type": "response.create", **payload}
        backend_ws = MagicMock()
        backend_ws.send = AsyncMock()
        websocket = MagicMock()
        websocket.receive_text = AsyncMock(side_effect=[json.dumps(frame), Exception("stop")])
        handler = _make_streaming(websocket=websocket, backend_ws=backend_ws, request_data={})

        await handler.client_to_backend()

        sent = json.loads(backend_ws.send.await_args_list[0][0][0])
        body = sent["response"] if nested else sent
        assert body["input"][0]["id"] == "rs_orig"
        assert body["input"][0]["encrypted_content"] == "gAAAA-blob"
        assert body["input"][1] == {"type": "message", "role": "user", "content": "hi"}
        assert body["previous_response_id"] == "resp_orig"

    @pytest.mark.asyncio
    async def test_client_to_backend_leaves_unwrapped_frames_untouched(self):
        from unittest.mock import AsyncMock

        frame = json.dumps({"type": "response.create", "input": "hello", "previous_response_id": "resp_raw"})
        backend_ws = MagicMock()
        backend_ws.send = AsyncMock()
        websocket = MagicMock()
        websocket.receive_text = AsyncMock(side_effect=[frame, Exception("stop")])
        handler = _make_streaming(websocket=websocket, backend_ws=backend_ws, request_data={})

        await handler.client_to_backend()

        assert backend_ws.send.await_args_list[0][0][0] == frame

    @pytest.mark.asyncio
    async def test_backend_to_client_wraps_ids_when_affinity_is_enabled(self):
        import asyncio
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        from litellm.responses.utils import ResponsesAPIRequestUtils

        reasoning_item = {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA-blob", "summary": []}
        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps(
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"type": "reasoning", "id": "rs_1", "summary": []},
                    }
                ),
                json.dumps(
                    {
                        "type": "response.reasoning_summary_text.delta",
                        "item_id": "rs_1",
                        "output_index": 0,
                        "summary_index": 0,
                        "delta": "thinking",
                    }
                ),
                json.dumps({"type": "response.output_item.done", "output_index": 0, "item": dict(reasoning_item)}),
                json.dumps(
                    {
                        "type": "response.completed",
                        "response": {"id": "resp_1", "output": [dict(reasoning_item)], "usage": {"total_tokens": 3}},
                    }
                ),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={"litellm_metadata": dict(_AFFINITY_METADATA)},
            custom_llm_provider="openai",
        )

        await handler.backend_to_client()

        wrapped_content = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAA-blob", "dep-1")
        added, summary_delta, item_done, completed = (
            json.loads(call[0][0]) for call in websocket.send_text.await_args_list[:4]
        )
        assert item_done["item"]["encrypted_content"] == wrapped_content
        assert completed["response"]["id"] == ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id="dep-1", response_id="resp_1"
        )
        assert {
            added["item"]["id"],
            summary_delta["item_id"],
            item_done["item"]["id"],
            completed["response"]["output"][0]["id"],
        } == {ResponsesAPIRequestUtils._build_encrypted_item_id("dep-1", "rs_1")}
        assert completed["response"]["output"][0]["encrypted_content"] == wrapped_content
        await asyncio.sleep(0)
        logged = logging_obj.dispatch_success_handlers.await_args[0][0]
        assert logged[0]["response"]["id"] == completed["response"]["id"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frame",
        [
            {"note": "a frame without a type"},
            {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 1, "delta": "ok"},
            {
                "type": "response.content_part.added",
                "item_id": "msg_1",
                "output_index": 1,
                "content_index": 0,
                "part": {"type": "output_text", "text": ""},
            },
            {"type": "response.output_item.done", "output_index": 1, "item": {"type": "message", "id": "msg_1"}},
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {"type": "reasoning", "id": "encitem_bGl0ZWxsbTptb2RlbF9pZDpkZXAtMTtpdGVtX2lkOnJzXzE="},
            },
        ],
        ids=["no-type", "message-delta", "message-content-part", "message-item", "already-encoded-reasoning"],
    )
    async def test_backend_to_client_forwards_events_affinity_does_not_own_unchanged(self, frame: dict[str, object]):
        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        raw_frame: Final = json.dumps(frame)
        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws: Final = MagicMock()
        backend_ws.recv = AsyncMock(side_effect=[raw_frame, Exception("stop")])
        handler: Final = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            request_data={"litellm_metadata": dict(_AFFINITY_METADATA)},
            custom_llm_provider="openai",
        )

        await handler.backend_to_client()

        assert websocket.send_text.await_args_list[0][0][0] == raw_frame

    @pytest.mark.asyncio
    async def test_backend_to_client_wraps_only_response_id_without_affinity(self):
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        from litellm.responses.utils import ResponsesAPIRequestUtils

        reasoning_item = {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA-blob", "summary": []}
        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps({"type": "response.output_item.done", "output_index": 0, "item": dict(reasoning_item)}),
                json.dumps(
                    {"type": "response.completed", "response": {"id": "resp_1", "output": [dict(reasoning_item)]}}
                ),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={"litellm_metadata": {"model_info": {"id": "dep-1"}}},
            custom_llm_provider="openai",
        )

        await handler.backend_to_client()

        item_done = json.loads(websocket.send_text.await_args_list[0][0][0])
        assert item_done["item"] == reasoning_item
        completed = json.loads(websocket.send_text.await_args_list[1][0][0])
        assert completed["response"]["id"] == ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id="dep-1", response_id="resp_1"
        )
        assert completed["response"]["output"][0] == reasoning_item

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure_frame, expected_status, expected_message",
        [
            (
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "invalid_encrypted_content",
                        "message": "The encrypted content for item rs_1 could not be verified.",
                    },
                },
                400,
                "The encrypted content for item rs_1 could not be verified.",
            ),
            (
                {
                    "type": "response.failed",
                    "response": {
                        "id": "resp_1",
                        "status": "failed",
                        "error": {"code": "server_error", "message": "upstream blew up"},
                    },
                },
                500,
                "upstream blew up",
            ),
            (
                {"type": "error", "code": "rate_limit_exceeded", "message": "Rate limit reached for gpt-5.6"},
                429,
                "Rate limit reached for gpt-5.6",
            ),
        ],
    )
    async def test_backend_to_client_books_failure_frames_as_failures(
        self, failure_frame: dict[str, object], expected_status: int, expected_message: str
    ):
        import asyncio
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}),
                json.dumps(failure_frame),
                Exception("stop"),
            ]
        )
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        logging_obj.dispatch_failure_handlers = AsyncMock()
        logging_obj.response_cost_calculator = MagicMock(return_value=0.0)
        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            authorized_model="gpt-5.6",
            custom_llm_provider="openai",
        )

        await handler.backend_to_client()
        await asyncio.sleep(0)

        logging_obj.dispatch_success_handlers.assert_not_awaited()
        logging_obj.dispatch_failure_handlers.assert_awaited_once()
        exception = logging_obj.dispatch_failure_handlers.await_args[0][0]
        assert exception.status_code == expected_status
        assert expected_message in str(exception)

    @pytest.mark.asyncio
    async def test_backend_to_client_logs_each_turn_as_its_own_call(self, monkeypatch):
        import asyncio
        import time
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.types.utils import CallTypes

        pre_calls: list[tuple[str, object]] = []
        successes: list[tuple[str, list[object]]] = []
        failures: list[tuple[str, Exception]] = []
        partial_usage: list[tuple[str, int, float]] = []

        def record_pre_call(self, input, api_key, model=None, additional_args=None):
            pre_calls.append((self.litellm_call_id, self.model_call_details["messages"]))

        reservations: dict[str, tuple[object, object]] = {}

        def record_reservation(self):
            metadata = self.litellm_params["metadata"]
            reservations[self.litellm_call_id] = (
                metadata.get("user_api_key_budget_reservation"),
                metadata["user_api_key_auth"].budget_reservation,
            )

        async def record_success(self, result, **kwargs):
            record_reservation(self)
            successes.append((self.litellm_call_id, [event["type"] for event in result]))

        async def record_failure(self, exception, traceback_exception, **kwargs):
            record_reservation(self)
            failures.append((self.litellm_call_id, exception))

        def record_partial(self, usage, response_cost):
            partial_usage.append((self.litellm_call_id, usage.total_tokens, response_cost))

        monkeypatch.setattr(Logging, "pre_call", record_pre_call)
        monkeypatch.setattr(Logging, "dispatch_success_handlers", record_success)
        monkeypatch.setattr(Logging, "dispatch_failure_handlers", record_failure)
        monkeypatch.setattr(Logging, "record_partial_usage_for_failure", record_partial)
        monkeypatch.setattr(Logging, "response_cost_calculator", lambda self, result: 0.01)
        connection_logging = Logging(
            model="gpt-5.4",
            messages=[],
            stream=False,
            call_type=CallTypes.aresponses_websocket.value,
            start_time=time.time(),
            litellm_call_id="connection-call",
            function_id="connection-call",
        )
        reservation = {"reserved_cost": 0.5, "entries": [], "finalized": False}
        connection_logging.litellm_params = {
            "metadata": {
                "user_api_key_budget_reservation": reservation,
                "user_api_key_auth": UserAPIKeyAuth(api_key="sk-hashed", budget_reservation=reservation),
            }
        }

        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        backend_ws = MagicMock()
        backend_ws.recv = AsyncMock(
            side_effect=[
                json.dumps({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}),
                json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp_1",
                            "status": "completed",
                            "output": [],
                            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                        },
                    }
                ),
                json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "bad turn"}}),
                Exception("stop"),
            ]
        )
        handler = _make_streaming(
            websocket=websocket, backend_ws=backend_ws, logging_obj=connection_logging, request_data={}
        )
        handler._record_client_frame(json.dumps({"type": "response.create", "input": "first question"}))
        handler._record_client_frame(json.dumps({"type": "response.create", "input": "second question"}))

        await handler.backend_to_client()
        await asyncio.sleep(0)

        (first_turn, first_messages), (second_turn, second_messages) = pre_calls
        assert len({first_turn, second_turn, "connection-call"}) == 3
        assert first_messages == [{"role": "user", "content": "first question"}]
        assert second_messages == [{"role": "user", "content": "second question"}]
        assert successes == [(first_turn, ["response.created", "response.completed"])]
        ((failed_turn, exception),) = failures
        assert failed_turn == second_turn
        assert "bad turn" in str(exception)
        assert partial_usage == [(second_turn, 0, 0.01)]
        assert connection_logging.litellm_call_id == "connection-call"
        assert reservations[first_turn] == (reservation, reservation)
        assert reservations[second_turn] == (None, None)

    @pytest.mark.parametrize("nested", [False, True], ids=["flat-frame", "nested-frame"])
    def test_each_turn_logs_every_input_item_of_its_frame(self, nested: bool) -> None:
        from litellm.integrations.custom_logger import CustomLogger
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.types.utils import CallTypes

        class PreCallRecorder(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.logged_messages: tuple[tuple[object, object], ...] = ()

            def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
                self.logged_messages = (*self.logged_messages, (messages, kwargs["messages"]))

        turn_input: Final = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather in Bogota?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Bogota"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": 14}'},
        ]
        recorder: Final = PreCallRecorder()
        connection_logging: Final = Logging(
            model="gpt-5.4",
            messages=[],
            stream=False,
            call_type=CallTypes.aresponses_websocket.value,
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="connection-call",
            function_id="connection-call",
            dynamic_input_callbacks=[recorder],
        )
        connection_logging.litellm_params = {"metadata": {}}
        handler: Final = _make_streaming(logging_obj=connection_logging, request_data={})

        params: Final = {"input": turn_input}
        frame: Final = (
            {"type": "response.create", "response": params} if nested else {"type": "response.create", **params}
        )

        handler._record_client_frame(json.dumps(frame))

        assert recorder.logged_messages == ((turn_input, turn_input),)

    @pytest.mark.asyncio
    async def test_bidirectional_forward_returns_the_provider_failure(self):
        import asyncio
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        backend_drained = asyncio.Event()
        backend_events = [
            json.dumps({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}),
            json.dumps(
                {
                    "type": "error",
                    "status": 400,
                    "error": {
                        "type": "invalid_request_error",
                        "code": "invalid_encrypted_content",
                        "message": "could not be verified",
                    },
                }
            ),
        ]

        async def recv(decode=False):
            if backend_events:
                return backend_events.pop(0)
            backend_drained.set()
            raise Exception("stop")

        async def receive_text():
            await backend_drained.wait()
            raise Exception("client gone")

        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = receive_text
        backend_ws = MagicMock()
        backend_ws.recv = recv
        backend_ws.send = AsyncMock()
        backend_ws.close = AsyncMock()
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        logging_obj.dispatch_failure_handlers = AsyncMock()
        logging_obj.response_cost_calculator = MagicMock(return_value=0.0)
        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            authorized_model="gpt-5.6",
            custom_llm_provider="openai",
        )

        failure = await handler.bidirectional_forward()

        assert isinstance(failure, Exception)
        assert failure.status_code == 400
        assert "could not be verified" in str(failure)

    @pytest.mark.asyncio
    async def test_bidirectional_forward_returns_none_after_a_completed_turn(self):
        import asyncio
        from unittest.mock import AsyncMock

        import websockets.exceptions  # noqa: F401  (lazy submodule must be importable)

        backend_drained = asyncio.Event()
        backend_events = [
            json.dumps(
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "output": [],
                        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    },
                }
            ),
        ]

        async def recv(decode=False):
            if backend_events:
                return backend_events.pop(0)
            backend_drained.set()
            raise Exception("stop")

        async def receive_text():
            await backend_drained.wait()
            raise Exception("client gone")

        websocket = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.receive_text = receive_text
        backend_ws = MagicMock()
        backend_ws.recv = recv
        backend_ws.send = AsyncMock()
        backend_ws.close = AsyncMock()
        logging_obj = MagicMock()
        logging_obj.dispatch_success_handlers = AsyncMock()
        logging_obj.copy_for_new_call.return_value = logging_obj
        logging_obj.dispatch_failure_handlers = AsyncMock()
        handler = _make_streaming(
            websocket=websocket,
            backend_ws=backend_ws,
            logging_obj=logging_obj,
            request_data={},
            authorized_model="gpt-5.6",
            custom_llm_provider="openai",
        )

        assert await handler.bidirectional_forward() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("connection_drop_params", [None, True, False], ids=["unset", "on", "off"])
@pytest.mark.parametrize(("drop_params", "upstream_calls", "last_frame"), [(True, 1, "response.completed"), (False, 0, "error")])
async def test_managed_socket_frame_drop_params_drops_a_malformed_field_as_http_does(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    connection_drop_params: bool | None,
    drop_params: bool,
    upstream_calls: int,
    last_frame: str,
) -> None:
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    api_base: Final = "http://provider.example/v1"
    chunk: Final = {"id": "chatcmpl-frame", "created": 1, "model": "chat-model", "object": "chat.completion.chunk"}
    sse: Final = (
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "BANANA"}, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    )
    upstream: Final = respx_mock.post(api_base + "/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text="".join(f"data: {json.dumps(frame)}\n\n" for frame in sse) + "data: [DONE]\n\n",
        )
    )
    websocket: Final = MagicMock()
    websocket.send_text = AsyncMock()
    handler: Final = ManagedResponsesWebSocketHandler(
        websocket=websocket,
        model="openai/chat_completions/chat-model",
        logging_obj=Logging(
            model="openai/chat_completions/chat-model",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        ),
        api_key="test-key",
        api_base=api_base,
        **({} if connection_drop_params is None else {"drop_params": connection_drop_params}),
    )

    await handler._process_response_create(
        json.dumps(
            {
                "type": "response.create",
                "input": "Reply with exactly the word BANANA.",
                "instructions": 5,
                "drop_params": drop_params,
            }
        )
    )

    frames: Final = [json.loads(call.args[0]) for call in websocket.send_text.await_args_list]
    assert frames[-1]["type"] == last_frame
    assert upstream.call_count == upstream_calls
    if drop_params:
        assert [message["role"] for message in json.loads(upstream.calls.last.request.content)["messages"]] == ["user"]
    else:
        assert (frames[-1]["status"], frames[-1]["error"]["param"]) == (400, "instructions")
