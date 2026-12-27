"""
Unit tests for OVHCloud AI Endpoints chat integration.
"""

import json
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm

from litellm.llms.ovhcloud.utils import OVHCloudException
from litellm.utils import get_optional_params


from litellm.llms.ovhcloud.chat.transformation import OVHCloudChatConfig

config = OVHCloudChatConfig()
model = "ovhcloud/Mistral-7B-Instruct-v0.3"


class TestOVHCloudConfig:
    def test_transform_request_basic(self):
        """Test basic request transformation"""
        transformed_request = config.transform_request(
            model,
            messages=[{"role": "user", "content": "Hello, world!"}],
            optional_params={},
            litellm_params={},
            headers={},
        )

        assert transformed_request["model"] == model
        assert transformed_request["messages"] == [
            {"role": "user", "content": "Hello, world!"}
        ]

    def test_transform_request_with_extra_body(self):
        """Test request transformation with extra_body parameters"""
        transformed_request = config.transform_request(
            model,
            messages=[{"role": "user", "content": "Hello, world!"}],
            optional_params={"extra_body": {"custom_param": "custom_value"}},
            litellm_params={},
            headers={},
        )

        assert transformed_request["custom_param"] == "custom_value"
        assert transformed_request["messages"] == [
            {"role": "user", "content": "Hello, world!"}
        ]

    def test_map_openai_params(self):
        """Test OpenAI parameter mapping"""
        non_default_params = {
            "temperature": 0.7,
            "max_tokens": 100,
            "top_p": 0.9,
        }

        mapped_params = config.map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=False,
        )

        assert mapped_params["temperature"] == 0.7
        assert mapped_params["max_tokens"] == 100
        assert mapped_params["top_p"] == 0.9

    def test_get_error_class(self):
        """Test error class creation"""
        error = config.get_error_class(
            error_message="Test error",
            status_code=400,
            headers={"Content-Type": "application/json"},
        )

        assert isinstance(error, OVHCloudException)
        assert error.message == "Test error"
        assert error.status_code == 400

    @pytest.mark.parametrize(
        "model",
        [
            "Meta-Llama-3_3-70B-Instruct",
            "Meta-Llama-3_1-70B-Instruct",
            "Mixtral-8x7B-Instruct-v0.1",
            "gpt-oss-120b",
            "some-model-not-in-the-cost-map",
        ],
    )
    def test_tools_not_filtered_by_static_model_map(self, model):
        """
        OVHCloud AI Endpoints are OpenAI-compatible; tools/tool_choice must pass
        through for any model. The server is responsible for rejecting unsupported
        tool calls — LiteLLM must not strip them based on a stale static catalog.
        """

        params = get_optional_params(
            model=model,
            custom_llm_provider="ovhcloud",
            tools=[
                {
                    "type": "function",
                    "function": {"name": "x", "parameters": {}},
                }
            ],
            tool_choice="auto",
        )

        assert "tools" in params
        assert "tool_choice" in params


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_custom_api_base_uses_chat_completions_endpoint(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "https://custom.ovh.test/v1"
    request_messages: Final = [{"role": "user", "content": "Hello"}]
    route: Final = respx_mock.post(f"{api_base}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-ovh",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-oss-120b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OVH reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )
    )

    response: Final = litellm.completion(
        model="ovhcloud/gpt-oss-120b",
        messages=request_messages,
        api_key="offline",
        api_base=api_base,
        max_tokens=10,
        num_retries=0,
        max_retries=0,
    )

    request: Final = route.calls.last.request
    request_body: Final = json.loads(request.content)
    assert str(request.url) == f"{api_base}/chat/completions"
    assert request_body == {
        "max_tokens": 10,
        "messages": request_messages,
        "model": "gpt-oss-120b",
    }
    assert response.choices[0].message.content == "OVH reply"
    assert response.model == "gpt-oss-120b"
    assert response.usage.total_tokens == 3
