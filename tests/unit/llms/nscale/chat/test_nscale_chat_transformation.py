import os
from collections.abc import Mapping
from typing import Final
from unittest.mock import patch

import httpx
import respx

import litellm
from litellm.litellm_core_utils.core_helpers import loads_json_object
from litellm.llms.nscale.chat.transformation import NscaleConfig


class TestNscaleConfig:
    def setup_method(self):
        self.config = NscaleConfig()

    def test_custom_llm_provider(self):
        """Test that custom_llm_provider returns the correct value"""
        assert self.config.custom_llm_provider == "nscale"

    def test_get_api_key(self):
        """Test that get_api_key returns the correct API key"""
        # Test with provided API key
        assert self.config.get_api_key("test-key") == "test-key"

        # Test with environment variable
        with patch(
            "litellm.llms.nscale.chat.transformation.get_secret_str",
            return_value="env-key",
        ):
            assert self.config.get_api_key() == "env-key"

        # Test with patching environment variable
        with patch.dict(os.environ, {"NSCALE_API_KEY": "env-key"}):
            assert self.config.get_api_key() == "env-key"

    def test_get_api_base(self):
        """Test that get_api_base returns the correct API base URL"""
        # Test with provided API base
        assert (
            self.config.get_api_base("https://custom-base.com")
            == "https://custom-base.com"
        )

        # Test with environment variable
        with patch(
            "litellm.llms.nscale.chat.transformation.get_secret_str",
            return_value="https://env-base.com",
        ):
            assert self.config.get_api_base() == "https://env-base.com"

        # Test with default API base
        with patch(
            "litellm.llms.nscale.chat.transformation.get_secret_str", return_value=None
        ):
            assert self.config.get_api_base() == NscaleConfig.API_BASE_URL


@respx.mock
def test_completion_sends_the_tool_calling_params_nscale_documents():
    sent_bodies: Final[list[Mapping[str, object] | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(loads_json_object(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-nscale",
                "object": "chat.completion",
                "created": 1,
                "model": "meta-llama/Llama-3.3-70B-Instruct",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            },
        )

    respx.post(f"{NscaleConfig.API_BASE_URL}/chat/completions").mock(side_effect=respond)
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
        }
    ]

    litellm.completion(
        model="nscale/meta-llama/Llama-3.3-70B-Instruct",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        api_key="test-key",
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=False,
        max_completion_tokens=64,
        seed=7,
    )

    (sent_body,) = sent_bodies
    assert sent_body is not None
    assert {key: sent_body.get(key) for key in ("tools", "tool_choice", "parallel_tool_calls", "max_completion_tokens", "seed")} == {
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "max_completion_tokens": 64,
        "seed": 7,
    }
