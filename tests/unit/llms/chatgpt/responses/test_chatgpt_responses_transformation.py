"""
Tests for ChatGPT subscription Responses API transformation

Source: litellm/llms/chatgpt/responses/transformation.py
"""

import base64
import json
from collections.abc import Generator
from decimal import Decimal
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai.types.responses import ResponseInputMessageItem, ResponseInputText, ResponseOutputMessage, ResponseOutputText
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.chatgpt.authenticator import Authenticator
from litellm.llms.chatgpt.common_utils import get_chatgpt_default_instructions
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.chatgpt.responses.transformation import ChatGPTResponsesAPIConfig
from litellm.llms.openai.common_utils import OpenAIError
from litellm.llms.openai.responses.transformation import OPENAI_RESPONSES_API_MIN_MAX_OUTPUT_TOKENS
from litellm.main import responses_api_bridge_check
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes, LlmProviders
from litellm.utils import ProviderConfigManager


@pytest.fixture
def local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


class TestChatGPTResponsesAPITransformation:
    @pytest.mark.parametrize(
        ("requested_tier", "expected_tier"),
        [("default", "default"), ("priority", "priority"), ("fast", "priority")],
    )
    @pytest.mark.parametrize("effort", ["low", "high"])
    def test_chatgpt_preserves_service_tier(self, requested_tier: str, expected_tier: str, effort: str) -> None:
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-6.1-sol",
            input=[{"role": "user", "content": "Reply with OK"}],
            response_api_optional_request_params={
                "service_tier": requested_tier,
                "reasoning": {"effort": effort},
                "max_output_tokens": 16,
                "prompt_cache_options": {"ttl": "30m"},
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["service_tier"] == expected_tier
        assert request["reasoning"] == {"effort": effort}
        assert request["stream"] is True
        assert request["store"] is False
        assert request["max_output_tokens"] == 16
        assert "prompt_cache_options" not in request

    @pytest.mark.parametrize("requested_tier", [None, "auto", "flex", "unknown"])
    def test_chatgpt_does_not_introduce_unsupported_service_tier(self, requested_tier: str | None) -> None:
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-6.1-sol",
            input=[{"role": "user", "content": "Reply with OK"}],
            response_api_optional_request_params={} if requested_tier is None else {"service_tier": requested_tier},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "service_tier" not in request

    def test_chatgpt_sends_system_input_items_as_developer(self) -> None:
        system_string_item: Final = {"role": "system", "content": "Be brief."}
        system_blocks_item: Final = {
            "type": "message",
            "role": "system",
            "content": [{"type": "input_text", "text": "Answer in French."}],
        }
        user_item: Final = {"role": "user", "content": "Hello"}
        developer_item: Final = {"role": "developer", "content": "Use metric units."}
        request: Final = ChatGPTResponsesAPIConfig().transform_responses_api_request(
            model="chatgpt/gpt-6.1-sol",
            input=[system_string_item, user_item, system_blocks_item, developer_item],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["input"] == [
            {**system_string_item, "role": "developer"},
            user_item,
            {**system_blocks_item, "role": "developer"},
            developer_item,
        ]

    def test_chatgpt_accepts_sdk_response_objects_replayed_as_input(self) -> None:
        prior_reply: Final = ResponseOutputMessage(
            id="msg_1",
            type="message",
            role="assistant",
            status="completed",
            content=[ResponseOutputText(type="output_text", text="Hi!", annotations=[])],
        )
        system_item: Final = ResponseInputMessageItem(
            id="msg_2",
            type="message",
            role="system",
            content=[ResponseInputText(type="input_text", text="Answer in French.")],
        )
        user_item: Final = {"role": "user", "content": "Again"}
        request: Final = ChatGPTResponsesAPIConfig().transform_responses_api_request(
            model="chatgpt/gpt-6.1-sol",
            input=[prior_reply, system_item, user_item],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["input"] == [
            prior_reply.model_dump(exclude_none=True),
            {**system_item.model_dump(exclude_none=True), "role": "developer"},
            user_item,
        ]

    @pytest.mark.parametrize(
        "model_name",
        [
            "chatgpt/gpt-6-sol",
            "chatgpt/gpt-6-luna",
            "chatgpt/gpt-6-astra",
            "chatgpt/gpt-6.1-sol",
            "chatgpt/gpt-5.5",
            "chatgpt/gpt-5.6-luna",
            "chatgpt/gpt-5.6-sol",
            "chatgpt/gpt-5.6-terra",
            "chatgpt/gpt-5.4",
            "chatgpt/gpt-5.4-pro",
            "chatgpt/gpt-5.3-chat-latest",
            "chatgpt/gpt-5.3-instant",
            "chatgpt/gpt-5.3-codex",
            "chatgpt/gpt-5.3-codex-spark",
        ],
    )
    def test_chatgpt_provider_config_registration(self, model_name):
        config = ProviderConfigManager.get_provider_responses_api_config(
            model=model_name,
            provider=LlmProviders.CHATGPT,
        )

        assert config is not None
        assert isinstance(config, ChatGPTResponsesAPIConfig)
        assert config.custom_llm_provider == LlmProviders.CHATGPT

    @pytest.mark.parametrize(
        "model_name",
        [
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-6-astra",
            "gpt-6.1-sol",
            "gpt-5.5",
            "gpt-5.6-luna",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
        ],
    )
    def test_chatgpt_models_bridge_chat_completions_to_responses(
        self, model_name: str, local_model_cost_map: None
    ) -> None:
        """A chat completions request for these models must take the Responses bridge.

        These models also exist as openai chat models, so an unregistered
        chatgpt model resolves to mode "chat" here and never reaches the bridge.
        """
        model_info, resolved_model = responses_api_bridge_check(
            model=model_name,
            custom_llm_provider="chatgpt",
        )

        assert model_info["mode"] == "responses"
        assert resolved_model == model_name

    @patch("litellm.llms.chatgpt.responses.transformation.Authenticator")
    def test_chatgpt_responses_endpoint_url(self, mock_authenticator_class):
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_api_base.return_value = "https://chatgpt.example.com"
        mock_authenticator_class.return_value = mock_auth_instance

        config = ChatGPTResponsesAPIConfig()

        url = config.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://chatgpt.example.com/responses"

        custom_url = config.get_complete_url(api_base="https://custom.chatgpt.com", litellm_params={})
        assert custom_url == "https://custom.chatgpt.com/responses"

        url_with_slash = config.get_complete_url(api_base="https://chatgpt.example.com/", litellm_params={})
        assert url_with_slash == "https://chatgpt.example.com/responses"

    @patch("litellm.llms.chatgpt.responses.transformation.Authenticator")
    def test_validate_environment_headers(self, mock_authenticator_class):
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_access_token.return_value = "access-123"
        mock_auth_instance.get_account_id.return_value = "acct-123"
        mock_authenticator_class.return_value = mock_auth_instance

        config = ChatGPTResponsesAPIConfig()
        litellm_params = GenericLiteLLMParams(litellm_session_id="session-123")
        headers = config.validate_environment(
            headers={"originator": "custom-origin"},
            model="gpt-5.2",
            litellm_params=litellm_params,
        )

        assert headers["Authorization"] == "Bearer access-123"
        assert headers["ChatGPT-Account-Id"] == "acct-123"
        assert headers["originator"] == "custom-origin"
        assert headers["content-type"] == "application/json"
        assert headers["accept"] == "text/event-stream"
        assert headers["session_id"] == "session-123"

    @pytest.mark.parametrize(
        "model_name",
        [
            "chatgpt/gpt-5.2-codex",
            "chatgpt/gpt-5.3-codex",
        ],
    )
    def test_chatgpt_forces_streaming_and_reasoning_include(self, model_name):
        config = ChatGPTResponsesAPIConfig()
        request = config.transform_responses_api_request(
            model=model_name,
            input="hi",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["stream"] is True
        assert "reasoning.encrypted_content" in request["include"]
        assert request["instructions"].startswith("You are Codex, based on GPT-5.")

    @pytest.mark.parametrize(
        "model_name",
        [
            "chatgpt/gpt-5.2-codex",
            "chatgpt/gpt-5.3-codex-spark",
        ],
    )
    def test_chatgpt_drops_unsupported_responses_params(self, model_name):
        config = ChatGPTResponsesAPIConfig()
        request = config.transform_responses_api_request(
            model=model_name,
            input="hi",
            response_api_optional_request_params={
                # unsupported by ChatGPT Codex
                "user": "user_123",
                "temperature": 0.2,
                "top_p": 0.9,
                "context_management": [{"type": "compaction", "compact_threshold": 200000}],
                "metadata": {"foo": "bar"},
                "stream_options": {"include_usage": True},
                # supported and should be preserved
                "max_output_tokens": 123,
                "truncation": "auto",
                "previous_response_id": "resp_123",
                "reasoning": {"effort": "medium"},
                "tools": [{"type": "function", "function": {"name": "hello"}}],
                "tool_choice": {"type": "function", "function": {"name": "hello"}},
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "user" not in request
        assert "temperature" not in request
        assert "top_p" not in request
        assert "context_management" not in request
        assert "metadata" not in request
        assert "stream_options" not in request

        assert request["max_output_tokens"] == 123
        assert request["truncation"] == "auto"
        assert request["previous_response_id"] == "resp_123"
        assert request["reasoning"] == {"effort": "medium"}
        assert request["tools"] == [{"type": "function", "function": {"name": "hello"}}]
        assert request["tool_choice"] == {
            "type": "function",
            "function": {"name": "hello"},
        }

    @pytest.mark.parametrize("parallel_tool_calls", [True, False])
    def test_chatgpt_preserves_parallel_tool_calls(self, parallel_tool_calls: bool) -> None:
        """parallel_tool_calls is validated by the Codex backend and must not
        be dropped by the allowed-keys filter."""
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-5.3-codex",
            input="hi",
            response_api_optional_request_params={
                "parallel_tool_calls": parallel_tool_calls,
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["parallel_tool_calls"] is parallel_tool_calls

    def test_chatgpt_responses_lite_restores_stripped_false(self) -> None:
        """Regression: a Responses-Lite request (codex >= 0.144, gpt-5.6-*)
        carries parallel_tool_calls=false; dropping it made the backend
        reject every request with
        "X-OpenAI-Internal-Codex-Responses-Lite requires `parallel_tool_calls`
        to be false."."""
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-5.6-sol",
            input="hi",
            response_api_optional_request_params={
                "parallel_tool_calls": False,
                "reasoning": {"context": "all_turns"},
            },
            litellm_params=GenericLiteLLMParams(),
            headers={"X-OpenAI-Internal-Codex-Responses-Lite": "true"},
        )

        assert request["parallel_tool_calls"] is False
        assert request["reasoning"]["context"] == "all_turns"

    def test_chatgpt_responses_lite_forces_lite_contract(self) -> None:
        """Under the Lite header the backend hard-rejects any other value,
        so true is normalized to false and reasoning.context is pinned."""
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-5.6-sol",
            input="hi",
            response_api_optional_request_params={
                "parallel_tool_calls": True,
                "reasoning": {"effort": "high"},
            },
            litellm_params=GenericLiteLLMParams(),
            headers={"x-openai-internal-codex-responses-lite": "true"},
        )

        assert request["parallel_tool_calls"] is False
        assert request["reasoning"] == {"effort": "high", "context": "all_turns"}

    def test_chatgpt_responses_lite_normalizes_omitted_fields(self) -> None:
        """codex 0.144.x can omit the reasoning object entirely; the Lite
        validator rejects the omission the same way."""
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-5.6-sol",
            input="hi",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={"x-openai-internal-codex-responses-lite": "true"},
        )

        assert request["parallel_tool_calls"] is False
        assert request["reasoning"] == {"context": "all_turns"}

    def test_chatgpt_unrelated_headers_do_not_trigger_lite_normalization(self) -> None:
        """Ordinary outbound headers (auth etc.) without the Lite marker must
        leave the request untouched."""
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-5.6-sol",
            input="hi",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={"Authorization": "Bearer token", "originator": "codex_cli_rs"},
        )

        assert "parallel_tool_calls" not in request
        assert "reasoning" not in request

    @pytest.mark.parametrize("header_value", ["false", "0", "no", ""])
    def test_chatgpt_responses_lite_falsy_header_is_ignored(self, header_value: str) -> None:
        config: Final = ChatGPTResponsesAPIConfig()
        request: Final = config.transform_responses_api_request(
            model="chatgpt/gpt-5.6-sol",
            input="hi",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={"x-openai-internal-codex-responses-lite": header_value},
        )

        assert "parallel_tool_calls" not in request
        assert "reasoning" not in request

    @pytest.mark.parametrize(
        ("model_name", "response_model"),
        [
            ("chatgpt/gpt-5.2-codex", "gpt-5.2-codex"),
            ("chatgpt/gpt-5.3-codex", "gpt-5.3-codex"),
        ],
    )
    def test_chatgpt_non_stream_sse_response_parsing(self, model_name: str, response_model: str):
        config = ChatGPTResponsesAPIConfig()
        response_payload = {
            "id": "resp_test",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": response_model,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello!"}],
                }
            ],
        }
        sse_body = "\n".join(
            [
                f"data: {json.dumps({'type': 'response.completed', 'response': response_payload})}",
                "data: [DONE]",
                "",
            ]
        )
        raw_response = httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
        logging_obj = MagicMock()

        parsed = config.transform_response_api_response(
            model=model_name,
            raw_response=raw_response,
            logging_obj=logging_obj,
        )

        assert parsed.output_text == "Hello!"

    @pytest.mark.parametrize(
        ("model_name", "response_model"),
        [
            ("chatgpt/gpt-5.2-codex", "gpt-5.2-codex"),
            ("chatgpt/gpt-5.3-codex", "gpt-5.3-codex"),
        ],
    )
    def test_chatgpt_non_stream_sse_response_recovers_output_items(self, model_name: str, response_model: str):
        config = ChatGPTResponsesAPIConfig()
        response_payload = {
            "id": "resp_test",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": response_model,
            "output": [],
        }
        streamed_output_item = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello from stream!"}],
        }
        sse_body = "\n".join(
            [
                f"data: {json.dumps({'type': 'response.output_item.done', 'output_index': 0, 'item': streamed_output_item})}",
                f"data: {json.dumps({'type': 'response.completed', 'response': response_payload})}",
                "data: [DONE]",
                "",
            ]
        )
        raw_response = httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
        logging_obj = MagicMock()

        parsed = config.transform_response_api_response(
            model=model_name,
            raw_response=raw_response,
            logging_obj=logging_obj,
        )

        assert parsed.output_text == "Hello from stream!"

    def test_chatgpt_non_stream_sse_recovers_whitespace_padded_chunks(self):
        """Chunks with leading whitespace before `data:` must still parse.

        `_strip_sse_data_from_chunk` only matches the prefix at position 0,
        so without an outer `.strip()` such chunks would fail JSON parsing
        and silently drop the contained event.
        """
        config = ChatGPTResponsesAPIConfig()
        response_payload = {
            "id": "resp_test",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-5.4",
            "output": [],
        }
        streamed_output_item = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Recovered from padded"}],
        }
        sse_body = "\n".join(
            [
                f"   data:  {json.dumps({'type': 'response.output_item.done', 'output_index': 0, 'item': streamed_output_item})}   ",
                f"\tdata: {json.dumps({'type': 'response.completed', 'response': response_payload})}",
                "data: [DONE]",
                "",
            ]
        )
        raw_response = httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
        logging_obj = MagicMock()

        parsed = config.transform_response_api_response(
            model="chatgpt/gpt-5.4",
            raw_response=raw_response,
            logging_obj=logging_obj,
        )

        assert parsed.output_text == "Recovered from padded"

    @pytest.mark.parametrize(
        "error_chunk",
        [
            {
                "type": "response.failed",
                "response": {"error": {"message": "ChatGPT upstream failed"}},
            },
            {
                "type": "error",
                "error": {"message": "ChatGPT upstream failed"},
            },
            {"type": "error", "code": "server_error", "message": "ChatGPT upstream failed"},
        ],
    )
    def test_chatgpt_non_stream_sse_response_raises_openai_error(self, error_chunk):
        config = ChatGPTResponsesAPIConfig()
        sse_body = "\n".join(
            [
                f"data: {json.dumps(error_chunk)}",
                "data: [DONE]",
                "",
            ]
        )
        raw_response = httpx.Response(502, headers={"content-type": "text/event-stream"}, text=sse_body)
        logging_obj = MagicMock()

        with pytest.raises(OpenAIError) as exc_info:
            config.transform_response_api_response(
                model="chatgpt/gpt-5.4",
                raw_response=raw_response,
                logging_obj=logging_obj,
            )

        assert exc_info.value.message == "ChatGPT upstream failed"
        assert exc_info.value.status_code == 502


def _fake_chatgpt_oauth_token(account_id: str) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account_id}}).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"{header}.{payload}.fake-signature"


def _gateway_authenticator() -> MagicMock:
    authenticator = MagicMock()
    authenticator.get_access_token.return_value = "gateway-access-token"
    authenticator.get_account_id.return_value = "acct-gateway"
    return authenticator


def _config_with(authenticator: MagicMock) -> ChatGPTResponsesAPIConfig:
    return ChatGPTResponsesAPIConfig(authenticator=authenticator)


class TestChatGPTClientCredentialForwarding:
    def test_client_chatgpt_oauth_wins_over_configured_key_and_gateway_login(self):
        authenticator = _gateway_authenticator()
        token = _fake_chatgpt_oauth_token("acct-alice")

        headers = _config_with(authenticator).validate_environment(
            headers={"Authorization": f"Bearer {token}", "originator": "codex_cli_rs"},
            model="gpt-5.4",
            litellm_params=GenericLiteLLMParams(api_key="configured-gateway-key", litellm_session_id="session-1"),
        )

        assert headers["Authorization"] == f"Bearer {token}"
        assert headers["ChatGPT-Account-Id"] == "acct-alice"
        assert headers["originator"] == "codex_cli_rs"
        assert headers["accept"] == "text/event-stream"
        assert [name for name in headers if name.lower() == "authorization"] == ["Authorization"]
        authenticator.get_access_token.assert_not_called()

    def test_explicit_account_header_wins_over_jwt_claim(self):
        token = _fake_chatgpt_oauth_token("acct-from-jwt")

        headers = _config_with(_gateway_authenticator()).validate_environment(
            headers={"authorization": f"Bearer {token}", "chatgpt-account-id": "acct-from-header"},
            model="gpt-5.4",
            litellm_params=GenericLiteLLMParams(),
        )

        assert headers["ChatGPT-Account-Id"] == "acct-from-header"
        assert [name for name in headers if name.lower() == "chatgpt-account-id"] == ["ChatGPT-Account-Id"]

    @pytest.mark.parametrize(
        "bearer", ["Bearer sk-proj-fake-platform-key", "Bearer not-a-jwt", "Bearer a.bm90LWpzb24.c"]
    )
    def test_non_chatgpt_bearer_falls_back_to_configured_key(self, bearer, tmp_path):
        authenticator = Authenticator(auth_file=str(tmp_path / "missing-default.json"))

        headers = ChatGPTResponsesAPIConfig(authenticator=authenticator).validate_environment(
            headers={"Authorization": bearer},
            model="gpt-5.4",
            litellm_params=GenericLiteLLMParams(api_key="configured-gateway-key"),
        )

        assert "ChatGPT-Account-Id" not in headers
        assert headers["Authorization"] == "Bearer configured-gateway-key"

    def test_configured_key_is_used_without_client_credential(self):
        authenticator = _gateway_authenticator()

        headers = _config_with(authenticator).validate_environment(
            headers={},
            model="gpt-5.4",
            litellm_params=GenericLiteLLMParams(api_key="configured-gateway-key"),
        )

        assert headers["Authorization"] == "Bearer configured-gateway-key"
        authenticator.get_access_token.assert_not_called()

    def test_gateway_login_is_used_without_client_credential_or_configured_key(self):
        headers = _config_with(_gateway_authenticator()).validate_environment(
            headers={},
            model="gpt-5.4",
            litellm_params=GenericLiteLLMParams(),
        )

        assert headers["Authorization"] == "Bearer gateway-access-token"
        assert headers["ChatGPT-Account-Id"] == "acct-gateway"

    def test_two_clients_never_share_a_credential(self):
        config = _config_with(_gateway_authenticator())
        alice = _fake_chatgpt_oauth_token("acct-alice")
        bob = _fake_chatgpt_oauth_token("acct-bob")

        forwarded = [
            config.validate_environment(
                headers={"Authorization": f"Bearer {token}"}, model="gpt-5.4", litellm_params=GenericLiteLLMParams()
            )
            for token in (alice, bob, alice)
        ]

        assert [h["Authorization"] for h in forwarded] == [f"Bearer {alice}", f"Bearer {bob}", f"Bearer {alice}"]
        assert [h["ChatGPT-Account-Id"] for h in forwarded] == ["acct-alice", "acct-bob", "acct-alice"]


class TestChatGPTResponsesMultiAccount:
    @pytest.fixture(autouse=True)
    def fixed_clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.time", lambda: 1700000000)

    @staticmethod
    def _write_auth_record(path: Path, token: str, account_id: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "access_token": token,
                    "account_id": account_id,
                    "expires_at": 4102444800,
                }
            )
        )

    def test_validate_environment_uses_per_model_auth_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        default_dir: Final = tmp_path / "default"
        monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(default_dir))
        monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)
        self._write_auth_record(default_dir / "auth.json", "token-default", "acct-default")
        file_a: Final = tmp_path / "account-a" / "auth.json"
        file_b: Final = tmp_path / "account-b" / "auth.json"
        self._write_auth_record(file_a, "token-a", "acct-a")
        self._write_auth_record(file_b, "token-b", "acct-b")

        config: Final = ChatGPTResponsesAPIConfig()

        headers_a: Final = config.validate_environment(
            headers={},
            model="gpt-6.1-sol",
            litellm_params=GenericLiteLLMParams(chatgpt_auth_file=str(file_a)),
        )
        headers_b: Final = config.validate_environment(
            headers={},
            model="gpt-6.1-sol",
            litellm_params=GenericLiteLLMParams(chatgpt_auth_file=str(file_b)),
        )
        headers_default: Final = config.validate_environment(
            headers={},
            model="gpt-6.1-sol",
            litellm_params=GenericLiteLLMParams(),
        )

        assert headers_a["Authorization"] == "Bearer token-a"
        assert headers_a["ChatGPT-Account-Id"] == "acct-a"
        assert headers_b["Authorization"] == "Bearer token-b"
        assert headers_b["ChatGPT-Account-Id"] == "acct-b"
        assert headers_default["Authorization"] == "Bearer token-default"
        assert headers_default["ChatGPT-Account-Id"] == "acct-default"


def test_chatgpt_non_stream_sse_keeps_an_output_item_whose_text_holds_unicode_line_separators() -> None:
    text: Final = "Hello\u2028from\u2029stream"
    output_item_done: Final = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]},
    }
    completed: Final = {
        "type": "response.completed",
        "response": {
            "id": "resp_test",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-6.1-sol",
            "output": [],
        },
    }
    sse_body: Final = "".join(
        f"data: {json.dumps(event, ensure_ascii=False)}\n" for event in (output_item_done, completed)
    )

    parsed: Final = ChatGPTResponsesAPIConfig().transform_response_api_response(
        model="chatgpt/gpt-6.1-sol",
        raw_response=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body),
        logging_obj=MagicMock(),
    )

    assert parsed.output_text == text


@pytest.fixture
def chatgpt_token_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "auth.json").write_text(
        json.dumps({"access_token": "token", "account_id": "acct", "expires_at": 4102444800})
    )
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("CHATGPT_AUTH_FILE", raising=False)


def _completed_codex_upstream(
    output_text: str, incomplete_reason: str | None = None, echoed_instructions: str | None = None
) -> MagicMock:
    status: Final = "completed" if incomplete_reason is None else "incomplete"

    def respond(request: httpx.Request) -> httpx.Response:
        completed: Final = {
            "type": f"response.{status}",
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": status,
                "incomplete_details": None if incomplete_reason is None else {"reason": incomplete_reason},
                "instructions": echoed_instructions or json.loads(request.content)["instructions"],
                "model": "gpt-5.5",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": output_text, "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"event: response.{status}\ndata: {json.dumps(completed)}\n\n".encode(),
        )

    return MagicMock(side_effect=respond)


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize("call", ["responses", "completion"])
def test_prompt_cache_key_keeps_one_session_header_across_requests(call: str) -> None:
    upstream: Final = _completed_codex_upstream("OK")
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream)))
    for _ in range(2):
        if call == "responses":
            litellm.responses(model="chatgpt/gpt-5.5", input="hi", prompt_cache_key="conv-123", client=client)
        else:
            litellm.completion(
                model="chatgpt/gpt-5.5",
                messages=[{"role": "user", "content": "hi"}],
                prompt_cache_key="conv-123",
                client=client,
            )

    assert [call.args[0].headers["session_id"] for call in upstream.call_args_list] == ["conv-123", "conv-123"]


_CITY_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
    "required": ["city", "country"],
    "additionalProperties": False,
}


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_responses_text_reaches_the_codex_backend_whole() -> None:
    text: Final = {
        "format": {"type": "json_schema", "name": "city", "schema": _CITY_SCHEMA, "strict": True},
        "verbosity": "low",
    }
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream)))

    litellm.responses(model="chatgpt/gpt-5.5", input="Where is the Eiffel Tower?", text=text, client=client)

    assert json.loads(upstream.call_args.args[0].content)["text"] == text


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    ("response_format", "expected_format"),
    [
        (
            {"type": "json_schema", "json_schema": {"name": "city", "schema": _CITY_SCHEMA, "strict": True}},
            {"type": "json_schema", "name": "city", "schema": _CITY_SCHEMA, "strict": True},
        ),
        ({"type": "json_object"}, {"type": "json_object"}),
    ],
)
def test_chat_response_format_reaches_the_codex_backend_as_text_format(
    response_format: dict[str, object], expected_format: dict[str, object]
) -> None:
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream)))

    litellm.completion(
        model="chatgpt/gpt-5.5",
        messages=[{"role": "user", "content": "Where is the Eiffel Tower? Answer in JSON."}],
        response_format=response_format,
        client=client,
    )

    assert json.loads(upstream.call_args.args[0].content)["text"]["format"] == expected_format


_JSON_INSTRUCTION: Final = "Reply in JSON with the keys city and country."


class _ForwardedRequest(TypedDict):
    instructions: ReadOnly[str]
    input: ReadOnly[list[dict[str, object]]]


_FORWARDED_REQUEST: Final = TypeAdapter(_ForwardedRequest)
_OBJECT_DICTS: Final = TypeAdapter(list[dict[str, object]])
_OBJECT_DICT: Final = TypeAdapter(dict[str, object])


_CITY_QUESTION: Final = "Paris is the capital of France. Return the city and country."


def _send_responses_with_instructions(
    instructions: str, text_format: dict[str, object], user_content: str = _CITY_QUESTION
) -> _ForwardedRequest:
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')
    litellm.responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=instructions,
        input=[{"role": "user", "content": user_content}],
        text={"format": text_format},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )
    return _FORWARDED_REQUEST.validate_json(upstream.call_args.args[0].content)


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    ("instructions", "user_content", "moved"),
    [
        (_JSON_INSTRUCTION, _CITY_QUESTION, _JSON_INSTRUCTION),
        (f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}", _CITY_QUESTION, _JSON_INSTRUCTION),
        (_JSON_INSTRUCTION, f"{_CITY_QUESTION} Answer as JSON.", _JSON_INSTRUCTION),
        ("Answer in French.", f"{_CITY_QUESTION} Answer as JSON.", "Answer in French."),
    ],
    ids=["caller_only", "with_codex_base", "input_also_says_json", "instructions_lack_json"],
)
def test_json_object_instructions_reach_the_codex_backend_as_a_leading_input_message(
    instructions: str, user_content: str, moved: str
) -> None:
    forwarded: Final = _send_responses_with_instructions(instructions, {"type": "json_object"}, user_content)

    assert forwarded["input"] == [
        {"role": "developer", "content": moved},
        {"role": "user", "content": user_content},
    ]
    assert forwarded["instructions"] == get_chatgpt_default_instructions()


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    ("instructions", "text_format", "forwarded_instructions"),
    [
        (
            _JSON_INSTRUCTION,
            {"type": "json_schema", "name": "city", "schema": _CITY_SCHEMA, "strict": True},
            f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}",
        ),
        (_JSON_INSTRUCTION, {"type": "text"}, f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}"),
        (get_chatgpt_default_instructions(), {"type": "json_object"}, get_chatgpt_default_instructions()),
        (" \n ", {"type": "json_object"}, f"{get_chatgpt_default_instructions()}\n\n \n "),
    ],
    ids=["json_schema", "text", "json_object_with_only_the_codex_base", "json_object_with_only_whitespace"],
)
def test_instructions_stay_in_the_codex_instructions_without_caller_text_to_move(
    instructions: str, text_format: dict[str, object], forwarded_instructions: str
) -> None:
    forwarded: Final = _send_responses_with_instructions(instructions, text_format)

    assert forwarded["instructions"] == forwarded_instructions
    assert forwarded["input"] == [{"role": "user", "content": _CITY_QUESTION}]


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    ("instructions", "forwarded_instructions", "forwarded_input"),
    [
        (
            "Reply in JSON.",
            "Be brief.",
            [{"role": "developer", "content": "Reply in JSON."}, {"role": "user", "content": _CITY_QUESTION}],
        ),
        (
            "Reply in JSON. Be brief. Use the keys city and country.",
            "Reply in JSON. Be brief. Use the keys city and country.",
            [{"role": "user", "content": _CITY_QUESTION}],
        ),
    ],
    ids=["after_the_base_prompt", "base_prompt_mid_text"],
)
def test_json_object_instructions_move_only_from_after_a_leading_custom_base_prompt(
    instructions: str,
    forwarded_instructions: str,
    forwarded_input: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHATGPT_DEFAULT_INSTRUCTIONS", "Be brief.")

    forwarded: Final = _send_responses_with_instructions(instructions, {"type": "json_object"})

    assert forwarded["instructions"] == forwarded_instructions
    assert forwarded["input"] == forwarded_input


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_json_object_compact_request_reaches_the_codex_backend_unchanged() -> None:
    upstream: Final = MagicMock(
        return_value=httpx.Response(
            200, json={"id": "resp_1", "object": "response.compaction", "created_at": 1, "output": []}
        )
    )

    litellm.compact_responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=_JSON_INSTRUCTION,
        input=[{"role": "user", "content": _CITY_QUESTION}],
        text={"format": {"type": "json_object"}},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )

    forwarded: Final = _FORWARDED_REQUEST.validate_json(upstream.call_args.args[0].content)
    assert forwarded["instructions"] == _JSON_INSTRUCTION
    assert forwarded["input"] == [{"role": "user", "content": _CITY_QUESTION}]


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    "compact_input", [_CITY_QUESTION, [{"role": "user", "content": _CITY_QUESTION}]], ids=["string", "list"]
)
def test_json_object_compact_request_with_base_prefixed_instructions_reaches_the_codex_backend_unchanged(
    compact_input: object,
) -> None:
    upstream: Final = MagicMock(
        return_value=httpx.Response(
            200, json={"id": "resp_1", "object": "response.compaction", "created_at": 1, "output": []}
        )
    )
    instructions: Final = f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}"

    litellm.compact_responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=instructions,
        input=compact_input,
        text={"format": {"type": "json_object"}},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )

    forwarded: Final = _OBJECT_DICT.validate_json(upstream.call_args.args[0].content)
    assert forwarded["instructions"] == instructions
    assert forwarded["input"] == compact_input


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    "instructions",
    ["  Reply in JSON with the keys city and country.\n  - city first\n", "\tReply in JSON with the keys city and country.  "],
    ids=["indented_lines_and_trailing_newline", "tab_and_trailing_spaces"],
)
def test_json_object_instructions_reach_the_codex_backend_with_the_callers_whitespace(instructions: str) -> None:
    forwarded: Final = _send_responses_with_instructions(instructions, {"type": "json_object"})

    assert forwarded["input"][0] == {"role": "developer", "content": instructions}
    assert forwarded["instructions"] == get_chatgpt_default_instructions()


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_json_object_request_whose_extra_body_sets_a_string_input_moves_the_instructions() -> None:
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')

    litellm.responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=_JSON_INSTRUCTION,
        input=[{"role": "user", "content": "Replaced by extra_body."}],
        extra_body={"input": _CITY_QUESTION},
        text={"format": {"type": "json_object"}},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )

    forwarded: Final = _FORWARDED_REQUEST.validate_json(upstream.call_args.args[0].content)
    assert forwarded["input"] == [
        {"role": "developer", "content": _JSON_INSTRUCTION},
        {"role": "user", "content": _CITY_QUESTION},
    ]
    assert forwarded["instructions"] == get_chatgpt_default_instructions()


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_json_object_request_with_an_empty_input_reaches_the_codex_backend_unchanged() -> None:
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')

    litellm.responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=_JSON_INSTRUCTION,
        input=[],
        text={"format": {"type": "json_object"}},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )

    forwarded: Final = _FORWARDED_REQUEST.validate_json(upstream.call_args.args[0].content)
    assert forwarded["input"] == []
    assert forwarded["instructions"] == f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}"


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_json_object_compact_request_with_an_empty_string_input_reaches_the_codex_backend_unchanged() -> None:
    upstream: Final = MagicMock(
        return_value=httpx.Response(
            200, json={"id": "resp_1", "object": "response.compaction", "created_at": 1, "output": []}
        )
    )
    instructions: Final = f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}"

    litellm.compact_responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=instructions,
        input="",
        text={"format": {"type": "json_object"}},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )

    forwarded: Final = _OBJECT_DICT.validate_json(upstream.call_args.args[0].content)
    assert forwarded["input"] == ""
    assert forwarded["instructions"] == instructions


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_json_object_request_is_sent_in_the_bytes_httpx_encodes_for_every_other_request() -> None:
    upstream: Final = _completed_codex_upstream('{"city": "東京", "country": "日本"}')
    instructions: Final = "JSONで答えてください。キーは city と country です。"

    litellm.responses(
        model="chatgpt/gpt-6.1-sol",
        instructions=instructions,
        input=[{"role": "user", "content": "東京は日本の首都です。"}],
        text={"format": {"type": "json_object"}},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )

    sent: Final = upstream.call_args.args[0].content
    assert _FORWARDED_REQUEST.validate_json(sent)["input"][0] == {"role": "developer", "content": instructions}
    assert sent == httpx.Request("POST", "https://chatgpt.com", json=json.loads(sent)).content


def _error_type_without_a_codex_call(text_format: dict[str, object], **unencodable: object) -> str:
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')
    try:
        litellm.responses(
            model="chatgpt/gpt-6.1-sol",
            instructions=_JSON_INSTRUCTION,
            text={"format": text_format},
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
            **{"input": [{"role": "user", "content": _CITY_QUESTION}], **unencodable},
        )
    except Exception as failure:
        assert not upstream.called
        return type(failure).__name__
    pytest.fail("a body httpx cannot encode was sent")


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    "unencodable",
    [
        {"max_output_tokens": float("nan")},
        {"input": [{"role": "user", "content": "Paris \ud800"}]},
        {"extra_body": {"price": Decimal("1.5")}},
    ],
    ids=["nan", "lone_surrogate", "decimal"],
)
def test_json_object_request_httpx_cannot_encode_fails_like_a_request_whose_instructions_stay(
    unencodable: dict[str, object],
) -> None:
    moved: Final = _error_type_without_a_codex_call({"type": "json_object"}, **unencodable)
    kept: Final = _error_type_without_a_codex_call(
        {"type": "json_schema", "name": "city", "schema": _CITY_SCHEMA, "strict": True}, **unencodable
    )

    assert moved == kept


@pytest.mark.usefixtures("chatgpt_token_dir")
async def test_async_json_object_request_moves_the_instructions_and_the_reply_shows_them() -> None:
    upstream: Final = _completed_codex_upstream('{"city": "Paris", "country": "France"}')

    reply: Final = await litellm.aresponses(
        model="chatgpt/gpt-6.1-sol",
        instructions=_JSON_INSTRUCTION,
        input=[{"role": "user", "content": _CITY_QUESTION}],
        text={"format": {"type": "json_object"}},
        client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(upstream))),
    )

    forwarded: Final = _FORWARDED_REQUEST.validate_json(upstream.call_args.args[0].content)
    assert forwarded["input"] == [
        {"role": "developer", "content": _JSON_INSTRUCTION},
        {"role": "user", "content": _CITY_QUESTION},
    ]
    assert forwarded["instructions"] == get_chatgpt_default_instructions()
    assert reply.instructions == f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}"


def _json_object_replies(
    stream: bool, echoed_instructions: str | None = None, **kwargs: object
) -> list[litellm.ResponsesAPIResponse]:
    response: Final = litellm.responses(
        model="chatgpt/gpt-6.1-sol",
        input=_CITY_QUESTION,
        text={"format": {"type": "json_object"}},
        stream=stream,
        client=HTTPHandler(
            client=httpx.Client(
                transport=httpx.MockTransport(
                    _completed_codex_upstream('{"city": "Paris"}', echoed_instructions=echoed_instructions)
                )
            )
        ),
        **kwargs,
    )
    return [event.response for event in response if event.type == "response.completed"] if stream else [response]


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("redacted", [False, True], ids=["logged", "message_redaction"])
def test_json_object_reply_shows_the_callers_instructions_after_they_move_into_input(
    stream: bool, redacted: bool
) -> None:
    replies: Final = _json_object_replies(stream, instructions=_JSON_INSTRUCTION, turn_off_message_logging=redacted)

    assert [reply.instructions for reply in replies] == [f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}"]


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_json_object_reply_keeps_instructions_chatgpt_echoes_when_they_are_not_the_codex_base_prompt(
    stream: bool,
) -> None:
    echoed: Final = "Instructions ChatGPT echoed back."

    replies: Final = _json_object_replies(stream, echoed_instructions=echoed, instructions=_JSON_INSTRUCTION)

    assert [reply.instructions for reply in replies] == [echoed]


_HOOK_INSTRUCTION: Final = "Reply in JSON with the key city only."


class _InstructionsRewritingHook(CustomLogger):
    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        return {**kwargs, "instructions": _HOOK_INSTRUCTION}


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_json_object_reply_shows_the_instructions_a_deployment_hook_sent(
    stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_InstructionsRewritingHook()])

    replies: Final = _json_object_replies(stream, instructions=_JSON_INSTRUCTION)

    assert [reply.instructions for reply in replies] == [f"{get_chatgpt_default_instructions()}\n\n{_HOOK_INSTRUCTION}"]


class _RequestRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[object] = []  # mutable-ok: collects what each logged call received

    def log_pre_api_call(self, model: object, messages: object, kwargs: dict[str, object]) -> None:
        match kwargs.get("additional_args"):
            case {"complete_input_dict": request}:
                self.requests.append(json.loads(json.dumps(request)))
            case _:
                pass


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_callbacks_log_a_json_object_request_with_the_callers_instructions_in_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _RequestRecorder()
    monkeypatch.setattr(litellm, "input_callback", [recorder])

    _send_responses_with_instructions(_JSON_INSTRUCTION, {"type": "json_object"})

    assert [
        {"instructions": request["instructions"], "input": request["input"]}
        for request in _OBJECT_DICTS.validate_python(recorder.requests)
    ] == [
        {
            "instructions": f"{get_chatgpt_default_instructions()}\n\n{_JSON_INSTRUCTION}",
            "input": [{"role": "user", "content": _CITY_QUESTION}],
        }
    ]


@pytest.mark.usefixtures("chatgpt_token_dir")
@pytest.mark.parametrize(
    ("max_tokens", "expected_max_output_tokens"),
    [(300, 300), (OPENAI_RESPONSES_API_MIN_MAX_OUTPUT_TOKENS - 1, OPENAI_RESPONSES_API_MIN_MAX_OUTPUT_TOKENS)],
)
def test_chat_max_tokens_reaches_the_codex_backend_no_lower_than_its_minimum(
    max_tokens: int, expected_max_output_tokens: int
) -> None:
    upstream: Final = _completed_codex_upstream("OK")
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream)))

    litellm.completion(
        model="chatgpt/gpt-5.5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=max_tokens,
        client=client,
    )

    assert json.loads(upstream.call_args.args[0].content)["max_output_tokens"] == expected_max_output_tokens


@pytest.mark.usefixtures("chatgpt_token_dir")
def test_non_stream_chat_cut_off_by_max_tokens_returns_the_partial_answer() -> None:
    upstream: Final = _completed_codex_upstream('{"capitals": ["Paris", "Ber', incomplete_reason="max_output_tokens")
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream)))

    response: Final = litellm.completion(
        model="chatgpt/gpt-5.5",
        messages=[{"role": "user", "content": "List capitals as JSON."}],
        max_tokens=16,
        client=client,
    )

    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.content == '{"capitals": ["Paris", "Ber'
