import json

from typing import Optional
from unittest.mock import AsyncMock, Mock, patch

import httpx2 as httpx
import pytest

import litellm
from litellm.llms.bedrock.common_utils import get_bedrock_chat_config
from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
    AmazonMoonshotConfig,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
import os

AWS_AUTH_PARAMS = {
    "aws_access_key_id": "AKIAEXAMPLE",
    "aws_secret_access_key": "secret",
    "aws_session_token": "token",
    "aws_region_name": "us-west-2",
    "aws_session_name": "session",
    "aws_role_name": "arn:aws:iam::000000000000:role/example",
    "aws_web_identity_token": "web-identity",
    "aws_sts_endpoint": "https://sts.us-west-2.amazonaws.com",
    "aws_bedrock_runtime_endpoint": "https://bedrock-runtime.us-west-2.amazonaws.com",
    "aws_external_id": "external",
    "aws_session_tags": [{"Key": "team", "Value": "genai"}],
}


def test_transform_request_never_resolves_aws_credentials():
    """A broken credential chain must not stop the request body from being built."""
    config = AmazonMoonshotConfig()

    transformed = config.transform_request(
        model="bedrock/invoke/moonshot.kimi-k2-thinking",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"aws_profile_name": "litellm-profile-that-does-not-exist", "max_tokens": 16},
        litellm_params={},
        headers={},
    )

    assert transformed["model"] == "moonshot.kimi-k2-thinking"
    assert transformed["max_tokens"] == 16
    assert "aws_profile_name" not in transformed


@pytest.mark.parametrize("role", ["assistant", "user", "system"])
def test_transform_request_sends_empty_content_as_written(role: str):
    """Bedrock accepts empty content, so the Moonshot API placeholder must not reach it."""
    messages = [{"role": "user", "content": "Hello"}, {"role": role, "content": ""}, {"role": "user", "content": "go"}]

    transformed = AmazonMoonshotConfig().transform_request(
        model="bedrock/invoke/moonshot.kimi-k2-thinking",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert transformed["messages"] == messages


@pytest.mark.parametrize("aws_param", sorted(AWS_AUTH_PARAMS))
def test_transform_request_keeps_aws_params_out_of_the_body(aws_param: str):
    config = AmazonMoonshotConfig()

    transformed = config.transform_request(
        model="bedrock/invoke/moonshot.kimi-k2-thinking",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={aws_param: AWS_AUTH_PARAMS[aws_param]},
        litellm_params={},
        headers={},
    )

    assert aws_param not in transformed


def test_transform_request_leaves_the_caller_aws_params_in_place_for_signing():
    """sign_request reads the aws_* keys off optional_params after transform_request runs."""
    config = AmazonMoonshotConfig()
    optional_params = dict(AWS_AUTH_PARAMS)

    config.transform_request(
        model="bedrock/invoke/moonshot.kimi-k2-thinking",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert optional_params == AWS_AUTH_PARAMS


class TestBedrockMoonshotInvoke:
    @staticmethod
    def _make_moonshot_response(content: str = "Hi!") -> Mock:
        """Build a Mock httpx.Response that AmazonMoonshotConfig.transform_response
        (which delegates to MoonshotChatConfig → OpenAI) can parse."""
        body = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "moonshot.kimi-k2-thinking",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        mock_resp = Mock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_resp.text = json.dumps(body)
        mock_resp.json = lambda: body
        return mock_resp

    def _invoke_with_mocked_post(
        self,
        *,
        messages: list,
        extra_kwargs: Optional[dict] = None,
        response_content: str = "Hi!",
    ) -> "tuple[Mock, object]":
        """Run a sync litellm.completion() with HTTPHandler.post patched to
        return a canned moonshot response. Returns (mock_post, response)."""
        client = HTTPHandler()
        mock_resp = self._make_moonshot_response(content=response_content)
        with patch.object(client, "post", new=Mock(return_value=mock_resp)) as mock_post:
            response = litellm.completion(
                model="bedrock/invoke/moonshot.kimi-k2-thinking",
                messages=messages,
                aws_access_key_id="fake",
                aws_secret_access_key="fake",
                aws_region_name="us-west-2",
                client=client,
                **(extra_kwargs or {}),
            )
        return mock_post, response

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_developer_role_translation(self):
        """Verify LiteLLM maps the ``developer`` role to ``system`` on the
        outgoing Bedrock invoke request, without hitting the network."""
        mock_post, response = self._invoke_with_mocked_post(
            messages=[
                {"role": "developer", "content": "Be a good bot!"},
                {"role": "user", "content": "Hello, how are you?"},
            ],
        )
        mock_post.assert_called_once()
        body = json.loads(mock_post.call_args.kwargs["data"])
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][0]["content"] == "Be a good bot!"
        assert body["messages"][1]["role"] == "user"
        assert response.choices[0].message.content is not None

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_message_with_name(self):
        """Verify a user message carrying a ``name`` field is serialized into
        the outgoing Bedrock invoke request without breaking the call."""
        mock_post, response = self._invoke_with_mocked_post(
            messages=[{"role": "user", "content": "Hello", "name": "test_name"}],
        )
        mock_post.assert_called_once()
        body = json.loads(mock_post.call_args.kwargs["data"])
        assert body["messages"][0]["role"] == "user"
        assert body["messages"][0]["content"] == "Hello"
        assert response is not None

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_content_list_handling(self):
        """Verify the inherited content-list-handling test passes against a
        mocked moonshot response (no network)."""
        mock_post, response = self._invoke_with_mocked_post(
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello, how are you?"}],
                }
            ],
        )
        mock_post.assert_called_once()
        assert response.choices[0].message.content is not None

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_pydantic_model_input(self):
        """Verify a completion call with a pydantic ``Message`` as input does
        not raise and produces a parseable response."""
        from litellm import Message

        mock_post, response = self._invoke_with_mocked_post(
            messages=[Message(content="Hello, how are you?", role="user")],
        )
        mock_post.assert_called_once()
        assert response is not None

    @pytest.mark.parametrize("response_format", [{"type": "text"}])
    def test_response_format_type_text_with_tool_calls_no_tool_choice(self, response_format):
        """Verify response_format + tools + drop_params sends a valid request
        and produces a response object."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the current weather in a given location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                },
            }
        ]
        mock_post, response = self._invoke_with_mocked_post(
            messages=[{"role": "user", "content": "What's the weather like in Boston today?"}],
            extra_kwargs={
                "response_format": response_format,
                "tools": tools,
                "drop_params": True,
            },
        )
        mock_post.assert_called_once()
        body = json.loads(mock_post.call_args.kwargs["data"])
        assert "tools" in body
        assert body["tools"][0]["function"]["name"] == "get_current_weather"
        assert response is not None

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_streaming(self):
        """Verify stream=True routes to the invoke-with-response-stream
        endpoint with the messages body. Iteration of the stream itself is
        not exercised here — moonshot streaming delegates to the OpenAI
        parser and is covered by the OpenAI test suite.
        """
        from litellm.utils import CustomStreamWrapper

        captured: dict = {}

        def fake_make_sync_call(**kwargs):
            captured.update(kwargs)
            # Return an empty iterator so the stream wrapper's iteration
            # doesn't try to parse real bytes.
            return iter([]), httpx.Headers()

        with patch(
            "litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation.make_sync_call",
            new=fake_make_sync_call,
        ):
            response = litellm.completion(
                model="bedrock/invoke/moonshot.kimi-k2-thinking",
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Hello, how are you?"}],
                    }
                ],
                stream=True,
                aws_access_key_id="fake",
                aws_secret_access_key="fake",
                aws_region_name="us-west-2",
            )
            assert isinstance(response, CustomStreamWrapper)

        assert captured, "make_sync_call was never invoked"
        assert captured["api_base"].endswith("/invoke-with-response-stream")
        body = json.loads(captured["data"])
        # Bedrock invoke does not put stream=true in the body (the URL
        # carries the streaming flag); verify the user message is present.
        assert body["messages"][0]["role"] == "user"

    @pytest.mark.usefixtures("fake_provider_credentials")
    async def test_completion_cost(self):
        """Verify LiteLLM computes a positive cost from a mocked Bedrock
        Moonshot response, using the local model cost map."""
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        litellm.model_cost = litellm.get_model_cost_map(url="")

        mock_response = self._make_moonshot_response()
        client = AsyncHTTPHandler()
        with patch.object(client, "post", new=AsyncMock(return_value=mock_response)):
            response = await litellm.acompletion(
                model="bedrock/invoke/moonshot.kimi-k2-thinking",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                aws_access_key_id="fake",
                aws_secret_access_key="fake",
                aws_region_name="us-west-2",
                client=client,
            )

        assert response._hidden_params["response_cost"] > 0


class TestBedrockMoonshotBasic:
    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_provider_detection_invoke(self):
        """Test that Bedrock Moonshot invoke models are correctly detected."""
        config = get_bedrock_chat_config("bedrock/invoke/moonshot.kimi-k2-thinking")
        assert config is not None
        assert config.__class__.__name__ == "AmazonMoonshotConfig"

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_provider_detection_converse(self):
        """Test that Bedrock Moonshot converse models are correctly detected."""
        config = get_bedrock_chat_config("bedrock/moonshot.kimi-k2-thinking")
        assert config is not None

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_config_initialization(self):
        """Test that AmazonMoonshotConfig initializes correctly."""
        config = get_bedrock_chat_config("invoke/moonshot.kimi-k2-thinking")
        assert config is not None
        assert config.custom_llm_provider == "bedrock"

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_supported_params(self):
        """Test that supported OpenAI params are correctly defined."""
        config = get_bedrock_chat_config("invoke/moonshot.kimi-k2-thinking")
        supported_params = config.get_supported_openai_params("moonshot.kimi-k2-thinking")

        # Should support these params
        assert "temperature" in supported_params
        assert "max_tokens" in supported_params
        assert "top_p" in supported_params
        assert "stream" in supported_params
        assert "tools" in supported_params
        assert "tool_choice" in supported_params

        # Should NOT support stop sequences on Bedrock
        assert "stop" not in supported_params

        # Should NOT support functions (use tools instead)
        assert "functions" not in supported_params

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_transform_request_strips_model_prefix(self):
        """Test that model ID prefixes are correctly stripped in transform_request."""
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
            AmazonMoonshotConfig,
        )

        config = AmazonMoonshotConfig()

        messages = [{"role": "user", "content": "Hello"}]

        # Test that bedrock/invoke/ prefix is stripped
        transformed = config.transform_request(
            model="bedrock/invoke/moonshot.kimi-k2-thinking",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # The model ID in the request body should be stripped
        assert transformed["model"] == "moonshot.kimi-k2-thinking"


class TestBedrockMoonshotReasoningContent:
    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_reasoning_content_extraction(self):
        """Test that reasoning content is extracted from <reasoning> tags."""
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
            AmazonMoonshotConfig,
        )

        config = AmazonMoonshotConfig()

        # Test with reasoning tags
        content_with_reasoning = "<reasoning>This is my thought process</reasoning>This is the answer"
        reasoning, content = config._extract_reasoning_from_content(content_with_reasoning)

        assert reasoning == "This is my thought process"
        assert content == "This is the answer"
        assert "<reasoning>" not in content

        # Test without reasoning tags
        content_without_reasoning = "This is just a regular answer"
        reasoning, content = config._extract_reasoning_from_content(content_without_reasoning)

        assert reasoning is None
        assert content == "This is just a regular answer"


class TestBedrockMoonshotToolCalling:
    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_tool_calling_supported(self):
        """Test that tool calling is supported for Kimi K2 Thinking model."""
        config = get_bedrock_chat_config("invoke/moonshot.kimi-k2-thinking")
        supported_params = config.get_supported_openai_params("moonshot.kimi-k2-thinking")

        # Kimi K2 Thinking DOES support tool calls (unlike kimi-thinking-preview)
        assert "tools" in supported_params
        assert "tool_choice" in supported_params

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_tool_call_request_format(self):
        """Test that tool call requests are formatted correctly."""
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
            AmazonMoonshotConfig,
        )

        config = AmazonMoonshotConfig()

        messages = [{"role": "user", "content": "What's the weather in San Francisco?"}]

        optional_params = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    },
                }
            ]
        }

        transformed = config.transform_request(
            model="bedrock/invoke/moonshot.kimi-k2-thinking",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        # Verify model ID is stripped
        assert transformed["model"] == "moonshot.kimi-k2-thinking"

        # Verify tools are included
        assert "tools" in transformed
        assert len(transformed["tools"]) == 1
        assert transformed["tools"][0]["function"]["name"] == "get_weather"


class TestBedrockMoonshotParameterValidation:
    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_stop_sequences_not_supported(self):
        """Test that stop sequences are correctly excluded from supported params."""
        config = get_bedrock_chat_config("invoke/moonshot.kimi-k2-thinking")
        supported_params = config.get_supported_openai_params("moonshot.kimi-k2-thinking")

        # Bedrock Moonshot doesn't support stopSequences field
        assert "stop" not in supported_params

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_temperature_range(self):
        """Test that temperature parameter is handled correctly."""
        # Moonshot models support temperature 0-1
        # This is handled by the parent MoonshotChatConfig class
        config = get_bedrock_chat_config("invoke/moonshot.kimi-k2-thinking")

        # Verify config exists and can handle temperature
        assert config is not None
        supported_params = config.get_supported_openai_params("moonshot.kimi-k2-thinking")
        assert "temperature" in supported_params


class TestBedrockMoonshotTransformations:
    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_transform_request_basic(self):
        """Test basic request transformation."""
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
            AmazonMoonshotConfig,
        )

        config = AmazonMoonshotConfig()

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]

        optional_params = {"temperature": 0.7, "max_tokens": 100}

        transformed = config.transform_request(
            model="bedrock/invoke/moonshot.kimi-k2-thinking",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        # Verify model ID is stripped
        assert transformed["model"] == "moonshot.kimi-k2-thinking"

        # Verify messages are included
        assert "messages" in transformed
        assert len(transformed["messages"]) >= 1

        # Verify optional params are included
        assert transformed["temperature"] == 0.7
        assert transformed["max_tokens"] == 100

    @pytest.mark.usefixtures("fake_provider_credentials")
    def test_transform_request_with_system_message(self):
        """Test request transformation with system message."""
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
            AmazonMoonshotConfig,
        )

        config = AmazonMoonshotConfig()

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]

        transformed = config.transform_request(
            model="moonshot.kimi-k2-thinking",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # System messages should be supported
        assert "messages" in transformed


_BEDROCK_K3_TOOLS = [
    {"type": "function", "function": {"name": "get_time"}},
    {"type": "function", "function": {"name": "get_weather"}},
]


def _bedrock_k3_request(model: str, tool_choice: object) -> dict:
    return AmazonMoonshotConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "What's the weather?"}],
        optional_params={"tools": _BEDROCK_K3_TOOLS, "tool_choice": tool_choice},
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize(
    "model", ["invoke/us.moonshotai.kimi-k3", "bedrock/invoke/global.moonshotai.kimi-k3", "moonshotai.kimi-k3.1"]
)
def test_bedrock_kimi_k3_gets_tool_choice_required_without_an_added_user_message(model: str):
    request = _bedrock_k3_request(model, "required")

    assert request["tool_choice"] == "required"
    assert request["messages"] == [{"role": "user", "content": "What's the weather?"}]


def test_bedrock_kimi_k3_named_tool_choice_is_sent_as_is():
    """Bedrock accepts a named tool_choice on K3 (observed live 2026-12-04), unlike Moonshot's own API."""
    named = {"type": "function", "function": {"name": "get_weather"}}
    request = _bedrock_k3_request("invoke/us.moonshotai.kimi-k3", named)

    assert request["tool_choice"] == named
    assert request["tools"] == _BEDROCK_K3_TOOLS
