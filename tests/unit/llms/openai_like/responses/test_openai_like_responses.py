"""
Tests for OpenAI-like Responses API support in the JSON provider system.
"""

import os
import sys
from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
)


class TestSimpleProviderConfigSupportedEndpoints:
    """Test the supported_endpoints field on SimpleProviderConfig."""

    def test_default_supported_endpoints(self):
        """supported_endpoints defaults to [] (chat always enabled, nothing else)"""
        from litellm.llms.openai_like.json_loader import SimpleProviderConfig

        config = SimpleProviderConfig(
            "test", {"base_url": "https://example.com", "api_key_env": "TEST_KEY"}
        )
        assert config.supported_endpoints == []

    def test_custom_supported_endpoints(self):
        """supported_endpoints can be set explicitly"""
        from litellm.llms.openai_like.json_loader import SimpleProviderConfig

        config = SimpleProviderConfig(
            "test",
            {
                "base_url": "https://example.com",
                "api_key_env": "TEST_KEY",
                "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
            },
        )
        assert "/v1/responses" in config.supported_endpoints
        assert "/v1/chat/completions" in config.supported_endpoints

    def test_responses_only_endpoint(self):
        """A provider can support only responses"""
        from litellm.llms.openai_like.json_loader import SimpleProviderConfig

        config = SimpleProviderConfig(
            "test",
            {
                "base_url": "https://example.com",
                "api_key_env": "TEST_KEY",
                "supported_endpoints": ["/v1/responses"],
            },
        )
        assert config.supported_endpoints == ["/v1/responses"]






class TestCreateResponsesConfigClass:
    """Test dynamic responses config class generation."""

    def _make_test_provider(self):
        from litellm.llms.openai_like.json_loader import SimpleProviderConfig

        return SimpleProviderConfig(
            "test_resp",
            {
                "base_url": "https://api.testresp.com/v1",
                "api_key_env": "TEST_RESP_API_KEY",
                "api_base_env": "TEST_RESP_API_BASE",
                "supported_endpoints": ["/v1/responses"],
            },
        )

    def test_generated_class_custom_llm_provider(self):
        """Generated class returns the provider slug"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()
        assert config.custom_llm_provider == "test_resp"

    def test_generated_class_get_complete_url(self):
        """Generated class builds correct responses URL"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        url = config.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://api.testresp.com/v1/responses"

    def test_generated_class_get_complete_url_with_override(self):
        """api_base override takes precedence"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        url = config.get_complete_url(
            api_base="https://custom.api.com/v1", litellm_params={}
        )
        assert url == "https://custom.api.com/v1/responses"

    def test_generated_class_get_complete_url_strips_trailing_slash(self):
        """Trailing slashes are stripped from base URL"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        url = config.get_complete_url(
            api_base="https://custom.api.com/v1/", litellm_params={}
        )
        assert url == "https://custom.api.com/v1/responses"

    def test_generated_class_validate_environment(self):
        """validate_environment sets Authorization header from env"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        with patch(
            "litellm.llms.openai_like.dynamic_config.get_secret_str",
            return_value="sk-test-key-123",
        ):
            headers = config.validate_environment(
                headers={}, model="test-model", litellm_params=None
            )
        assert headers["Authorization"] == "Bearer sk-test-key-123"

    def test_generated_class_validate_environment_litellm_params_override(self):
        """api_key from litellm_params takes precedence over env"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )
        from litellm.types.router import GenericLiteLLMParams

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        litellm_params = GenericLiteLLMParams(api_key="sk-override-key")
        headers = config.validate_environment(
            headers={}, model="test-model", litellm_params=litellm_params
        )
        assert headers["Authorization"] == "Bearer sk-override-key"

    def test_generated_class_inherits_openai_responses_methods(self):
        """Generated class inherits OpenAI Responses API transformation methods"""
        from litellm.llms.openai.responses.transformation import (
            OpenAIResponsesAPIConfig,
        )
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        # Should have inherited methods from OpenAIResponsesAPIConfig
        assert hasattr(config, "get_supported_openai_params")
        assert hasattr(config, "map_openai_params")
        assert hasattr(config, "transform_responses_api_request")
        assert hasattr(config, "transform_response_api_response")
        assert hasattr(config, "transform_streaming_response")

        # Verify inheritance chain
        assert isinstance(config, OpenAIResponsesAPIConfig)

    def test_generated_class_get_complete_url_uses_api_base_env(self):
        """get_complete_url falls back to api_base_env when api_base is None"""
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )

        provider = self._make_test_provider()
        config_cls = create_responses_config_class(provider)
        config = config_cls()

        with patch(
            "litellm.llms.openai_like.dynamic_config.get_secret_str",
            return_value="https://env-override.example.com/v1",
        ):
            url = config.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://env-override.example.com/v1/responses"


class TestProviderConfigManagerResponsesAPI:
    """Test that ProviderConfigManager integrates JSON responses providers."""

    def test_json_provider_with_responses_returns_config(self):
        """A JSON provider with /v1/responses returns a responses config"""
        from litellm.llms.openai_like.json_loader import (
            JSONProviderRegistry,
            SimpleProviderConfig,
        )
        from litellm.utils import ProviderConfigManager

        test_config = SimpleProviderConfig(
            "test_pcm_resp",
            {
                "base_url": "https://api.testpcm.com/v1",
                "api_key_env": "TEST_PCM_KEY",
                "supported_endpoints": ["/v1/responses"],
            },
        )
        JSONProviderRegistry._providers["test_pcm_resp"] = test_config
        try:
            config = ProviderConfigManager.get_provider_responses_api_config(
                provider="test_pcm_resp",
                model="some-model",
            )
            assert config is not None
            assert config.custom_llm_provider == "test_pcm_resp"
        finally:
            del JSONProviderRegistry._providers["test_pcm_resp"]

    def test_json_provider_without_responses_returns_none(self):
        """A JSON provider without /v1/responses returns None"""
        from litellm.utils import ProviderConfigManager

        # publicai only supports chat completions
        config = ProviderConfigManager.get_provider_responses_api_config(
            provider="publicai",
            model="some-model",
        )
        assert config is None

    def test_unknown_provider_returns_none(self):
        """A completely unknown provider returns None"""
        from litellm.utils import ProviderConfigManager

        config = ProviderConfigManager.get_provider_responses_api_config(
            provider="totally_unknown_provider_xyz",
            model="some-model",
        )
        assert config is None

    def test_standard_providers_still_work(self):
        """Existing enum-based providers still resolve correctly"""
        from litellm.types.utils import LlmProviders
        from litellm.utils import ProviderConfigManager

        config = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.OPENAI,
            model="gpt-4o",
        )
        assert config is not None

    def test_standard_provider_as_string_still_works(self):
        """Passing 'openai' as a string also works"""
        from litellm.utils import ProviderConfigManager

        config = ProviderConfigManager.get_provider_responses_api_config(
            provider="openai",
            model="gpt-4o",
        )
        assert config is not None

    def test_python_class_takes_priority_over_json(self):
        """If a provider has both a Python class and JSON config, Python wins"""
        from litellm.llms.openai_like.json_loader import (
            JSONProviderRegistry,
            SimpleProviderConfig,
        )
        from litellm.llms.perplexity.responses.transformation import (
            PerplexityResponsesConfig,
        )
        from litellm.utils import ProviderConfigManager

        # Inject perplexity into JSON registry with responses support
        test_config = SimpleProviderConfig(
            "perplexity",
            {
                "base_url": "https://api.perplexity.ai",
                "api_key_env": "PERPLEXITY_API_KEY",
                "supported_endpoints": ["/v1/responses"],
            },
        )
        original = JSONProviderRegistry._providers.get("perplexity")
        JSONProviderRegistry._providers["perplexity"] = test_config
        try:
            config = ProviderConfigManager.get_provider_responses_api_config(
                provider="perplexity",
                model="some-model",
            )
            # Should be the Python class, not the JSON-generated one
            assert isinstance(config, PerplexityResponsesConfig)
        finally:
            if original is not None:
                JSONProviderRegistry._providers["perplexity"] = original
            else:
                del JSONProviderRegistry._providers["perplexity"]


class TestStreamedOutputItemRequiredFields:
    def _config(self):
        from litellm.llms.openai_like.dynamic_config import (
            create_responses_config_class,
        )
        from litellm.llms.openai_like.json_loader import SimpleProviderConfig

        provider: Final = SimpleProviderConfig(
            "test_stream_items",
            {
                "base_url": "https://api.teststream.com/v1",
                "api_key_env": "TEST_STREAM_API_KEY",
                "supported_endpoints": ["/v1/responses"],
            },
        )
        return create_responses_config_class(provider)()

    def _sent_event(self, item: Mapping[str, object], event_type: str):
        from unittest.mock import MagicMock

        return self._config().transform_streaming_response(
            model="test-model",
            parsed_chunk={
                "type": event_type,
                "sequence_number": 12,
                "output_index": 1,
                "item": item,
            },
            logging_obj=MagicMock(),
        )

    def _client_view(self, item: Mapping[str, object], event_type: str):
        from openai.types.responses import ResponseStreamEvent
        from pydantic import TypeAdapter

        return TypeAdapter(ResponseStreamEvent).validate_json(
            self._sent_event(item, event_type).model_dump_json(exclude_none=True)
        )

    def test_message_item_without_content_reaches_the_client_with_an_empty_content_list(
        self,
    ):
        seen: Final = self._client_view(
            {
                "id": "msg-ap6tsd5a6h",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
            },
            "response.output_item.added",
        )

        assert seen.type == "response.output_item.added"
        assert seen.item.type == "message"
        assert seen.item.content == []

    def test_message_item_keeps_the_content_the_provider_sent(self):
        seen: Final = self._client_view(
            {
                "id": "msg-1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "1 2 3", "annotations": []}
                ],
            },
            "response.output_item.added",
        )

        assert [part.text for part in seen.item.content] == ["1 2 3"]

    def test_function_call_item_without_arguments_reaches_the_client_with_empty_arguments(
        self,
    ):
        seen: Final = self._client_view(
            {
                "id": "fc-q0mdlfmd8c",
                "type": "function_call",
                "status": "in_progress",
                "name": "get_weather",
                "call_id": "call_8d1e2a",
            },
            "response.output_item.added",
        )

        assert seen.item.type == "function_call"
        assert seen.item.arguments == ""
        assert (seen.item.name, seen.item.call_id) == ("get_weather", "call_8d1e2a")

    def test_function_call_item_keeps_the_arguments_the_provider_sent(self):
        seen: Final = self._client_view(
            {
                "id": "fc-q0mdlfmd8c",
                "type": "function_call",
                "status": "completed",
                "name": "get_weather",
                "call_id": "call_8d1e2a",
                "arguments": '{"city": "Paris"}',
            },
            "response.output_item.added",
        )

        assert seen.item.arguments == '{"city": "Paris"}'

    @pytest.mark.parametrize(
        "item, field",
        [
            (
                {
                    "id": "fc-q0mdlfmd8c",
                    "type": "function_call",
                    "status": "completed",
                    "name": "get_weather",
                    "call_id": "call_8d1e2a",
                },
                "arguments",
            ),
            (
                {
                    "id": "msg-ap6tsd5a6h",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                },
                "content",
            ),
        ],
    )
    def test_finished_item_is_not_given_an_empty_value_in_place_of_the_streamed_one(
        self, item: Mapping[str, object], field: str
    ):
        sent: Final = self._sent_event(item, "response.output_item.done")

        assert field not in sent.model_dump(exclude_none=True)["item"]


class TestStreamedResponseSnapshotOutput:
    def _client_view(self, response: Mapping[str, object], event_type: str) -> Mapping[str, object]:
        import json
        from unittest.mock import MagicMock

        from litellm.utils import ProviderConfigManager

        config: Final = ProviderConfigManager.get_provider_responses_api_config(provider="cysuo", model="glm-5.3")
        assert config is not None
        sent: Final = config.transform_streaming_response(
            model="glm-5.3",
            parsed_chunk={"type": event_type, "sequence_number": 0, "response": response},
            logging_obj=MagicMock(),
        )
        return json.loads(sent.model_dump_json(exclude_none=True))

    @pytest.mark.parametrize("event_type", ["response.created", "response.in_progress"])
    def test_snapshot_without_output_reaches_the_client_with_an_empty_output_list(self, event_type: str):
        seen: Final = self._client_view(
            {
                "id": "resp_0217d5",
                "object": "response",
                "created_at": 1797000000,
                "expire_at": 1797259200,
                "model": "glm-5.3",
                "status": "in_progress",
                "store": False,
            },
            event_type,
        )

        assert seen["type"] == event_type
        assert seen["response"]["output"] == []

    def test_snapshot_keeps_the_output_the_provider_sent(self):
        seen: Final = self._client_view(
            {
                "id": "resp_0217d5",
                "object": "response",
                "created_at": 1797000000,
                "model": "glm-5.3",
                "status": "in_progress",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hi", "annotations": []}],
                    }
                ],
            },
            "response.created",
        )

        assert [item["id"] for item in seen["response"]["output"]] == ["msg-1"]


class TestResponsesWebSocketSession:
    async def _session(self, provider: str, model: str) -> MagicMock:
        import json
        from unittest.mock import AsyncMock

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
        from litellm.utils import ProviderConfigManager

        websocket: Final = MagicMock()
        websocket.send_text = AsyncMock()
        websocket.close = AsyncMock()
        websocket.receive_text = AsyncMock(side_effect=ConnectionError("client left"))

        await BaseLLMHTTPHandler().async_responses_websocket(
            model=model,
            websocket=websocket,
            logging_obj=MagicMock(),
            responses_api_provider_config=ProviderConfigManager.get_provider_responses_api_config(
                provider=provider, model=model
            ),
            api_base="ftp://upstream.test/v1",
            api_key="sk-test",
            custom_llm_provider=provider,
            first_message=json.dumps({"type": "response.create", "input": "say hi"}),
            frame_guard=AsyncMock(side_effect=ValueError("blocked by guardrail")),
        )
        return websocket

    async def test_a_cysuo_websocket_turn_is_served_by_litellm_without_opening_a_socket_to_cysuo(self):
        import json

        websocket: Final = await self._session("cysuo", "glm-5.3")

        websocket.close.assert_not_awaited()
        assert json.loads(websocket.send_text.await_args.args[0])["error"]["message"] == "blocked by guardrail"

    async def test_an_empiriolabs_websocket_session_still_dials_the_empiriolabs_socket(self):
        websocket: Final = await self._session("empiriolabs", "deepseek-v4-flash")

        websocket.send_text.assert_not_awaited()
        assert "ftp://upstream.test/v1/responses?model=deepseek-v4-flash" in websocket.close.await_args.kwargs["reason"]


@pytest.mark.parametrize("convert", (True, None))
def test_custom_openai_passthrough_deployment_converts_agent_messages_only_when_opted_in(convert: bool | None) -> None:
    import json

    import httpx
    import respx

    import litellm

    agent_message: Final = {"type": "agent_message", "content": [{"type": "input_text", "text": "found it"}]}
    converted: Final = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "found it"}],
    }
    with respx.mock:
        route: Final = respx.post("https://backend.test/v1/responses").mock(
            return_value=httpx.Response(
                200, json={"id": "resp_1", "object": "response", "created_at": 1, "model": "m", "output": []}
            )
        )
        litellm.responses(
            model="custom_openai/m",
            input=[agent_message],
            api_base="https://backend.test/v1",
            api_key="<API_KEY>",
            model_info={"supported_endpoints": ["/v1/responses"]},
            convert_agent_messages=convert,
        )
    assert json.loads(route.calls.last.request.content)["input"] == [converted if convert else agent_message]


def test_openai_like_refuses_an_encrypted_agent_message_it_was_asked_to_convert() -> None:
    import base64

    import litellm
    from litellm.llms.openai_like.responses.transformation import OpenAILikeResponsesConfig
    from litellm.types.router import GenericLiteLLMParams

    ciphertext: Final = base64.urlsafe_b64encode(bytes([0x80, *range(96)])).decode()
    encrypted: Final = {
        "type": "agent_message",
        "content": [{"type": "encrypted_content", "encrypted_content": ciphertext}],
    }
    with pytest.raises(litellm.BadRequestError, match="encrypted_content"):
        OpenAILikeResponsesConfig().transform_responses_api_request(
            model="m",
            input=[encrypted],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(convert_agent_messages=True),
            headers={},
        )
