"""
Test MiniMax OpenAI-compatible API support
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final, get_args
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from litellm.llms.minimax.chat.transformation import MinimaxChatConfig
from litellm.types.llms.openai import REASONING_EFFORT


def test_minimax_chat_config():
    """Test that MinimaxChatConfig is properly configured"""
    config = MinimaxChatConfig()

    # Test get_api_base default
    api_base = config.get_api_base()
    assert api_base == "https://api.minimax.io/v1"

    # Test get_api_base with custom value
    custom_base = config.get_api_base(api_base="https://api.minimaxi.com/v1")
    assert custom_base == "https://api.minimaxi.com/v1"

    # Test get_complete_url
    complete_url = config.get_complete_url(
        api_base="https://api.minimax.io/v1",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert complete_url == "https://api.minimax.io/v1/chat/completions"


def test_minimax_chat_config_url_variations():
    """Test URL handling with different base URL formats"""
    config = MinimaxChatConfig()

    # Test with /v1 ending
    url1 = config.get_complete_url(
        api_base="https://api.minimax.io/v1",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
    )
    assert url1 == "https://api.minimax.io/v1/chat/completions"

    # Test with trailing slash
    url2 = config.get_complete_url(
        api_base="https://api.minimax.io/",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
    )
    assert url2 == "https://api.minimax.io/v1/chat/completions"

    # Test without trailing slash
    url3 = config.get_complete_url(
        api_base="https://api.minimax.io",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
    )
    assert url3 == "https://api.minimax.io/v1/chat/completions"

    # Test with full path already
    url4 = config.get_complete_url(
        api_base="https://api.minimax.io/v1/chat/completions",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
    )
    assert url4 == "https://api.minimax.io/v1/chat/completions"


def test_minimax_provider_routing():
    """Test that minimax provider is properly routed"""
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    # Test with minimax/ prefix
    model, provider, api_key, api_base = get_llm_provider(
        model="minimax/MiniMax-M2.1", api_base="https://api.minimax.io/v1"
    )
    assert provider == "minimax"
    assert model == "MiniMax-M2.1"


def test_minimax_provider_config_manager():
    """Test that ProviderConfigManager returns MinimaxChatConfig"""
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    config = ProviderConfigManager.get_provider_chat_config(model="MiniMax-M2.1", provider=LlmProviders.MINIMAX)

    assert config is not None
    assert isinstance(config, MinimaxChatConfig)


if __name__ == "__main__":
    # Run basic tests that don't require API key
    print("Testing MiniMax Chat Config...")
    test_minimax_chat_config()
    print("✓ Config test passed")

    print("\nTesting MiniMax Chat Config URL Variations...")
    test_minimax_chat_config_url_variations()
    print("✓ URL variations test passed")

    print("\nTesting MiniMax Provider Routing...")
    test_minimax_provider_routing()
    print("✓ Routing test passed")

    print("\nTesting MiniMax Provider Config Manager...")
    test_minimax_provider_config_manager()
    print("✓ Provider config manager test passed")

    print("\n✅ All basic tests passed!")


@pytest.fixture
def minimax_request_mock(
    local_model_cost_map: None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock.post("https://api.minimax.io/v1/chat/completions").respond(
        json={
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "MiniMax-M3.1-Flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21},
        }
    )


def _sent_body(model: str, request_mock: respx.Route, effort: str, drop_params: bool = True) -> Mapping[str, object]:
    litellm.completion(
        model=f"minimax/{model}",
        messages=[{"role": "user", "content": "What is the weather in Oslo?"}],
        api_key="fake-minimax-key",
        reasoning_effort=effort,
        drop_params=drop_params,
    )
    body: Final[Mapping[str, object]] = json.loads(request_mock.calls.last.request.content)
    return body


def _flash_effort_levels() -> tuple[str, ...]:
    levels: Final = litellm.get_model_info("MiniMax-M3.1-Flash", custom_llm_provider="minimax")[
        "reasoning_effort_levels"
    ]
    assert levels
    return tuple(levels)


def test_minimax_flash_forwards_every_declared_reasoning_effort(minimax_request_mock: respx.Route) -> None:
    """Issue #49574: reasoning_effort sent to MiniMax-M3.1-Flash was stripped before the upstream call."""
    levels: Final = _flash_effort_levels()
    sent: Final = tuple(
        _sent_body("MiniMax-M3.1-Flash", minimax_request_mock, effort)["reasoning_effort"] for effort in levels
    )
    assert sent == levels
    assert minimax_request_mock.call_count == len(levels)


def test_minimax_flash_cost_map_entry_is_a_priced_reasoning_model(local_model_cost_map: None) -> None:
    repo_root: Final = Path(litellm.__file__).parent.parent
    entries: Final = tuple(
        json.loads(path.read_text())["minimax/MiniMax-M3.1-Flash"]
        for path in (
            repo_root / "model_prices_and_context_window.json",
            repo_root / "litellm/model_prices_and_context_window_backup.json",
        )
    )
    assert entries[0] == entries[1]

    info: Final = litellm.get_model_info("MiniMax-M3.1-Flash", custom_llm_provider="minimax")
    assert info["supports_reasoning"] is True
    assert set(_flash_effort_levels()) <= set(get_args(REASONING_EFFORT))
    assert 0 < info["cache_read_input_token_cost"] < info["input_cost_per_token"] < info["output_cost_per_token"]


@pytest.mark.parametrize("model", ["MiniMax-M3.2", "MiniMax-Text-02"])
def test_minimax_forwards_reasoning_effort_for_an_unmapped_model(minimax_request_mock: respx.Route, model: str) -> None:
    """A MiniMax model newer than the cost map keeps reasoning_effort and thinking through the fallback rule."""
    assert f"minimax/{model}" not in litellm.model_cost
    assert "thinking" in MinimaxChatConfig().get_supported_openai_params(model=model)
    assert _sent_body(model, minimax_request_mock, "low", drop_params=False)["reasoning_effort"] == "low"


@pytest.mark.respx(assert_all_called=False)
def test_minimax_drops_reasoning_effort_for_a_known_non_reasoning_model(
    minimax_request_mock: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost["minimax/MiniMax-M3"], "supports_reasoning", False)
    litellm.get_model_info.cache_clear()

    assert "reasoning_effort" not in MinimaxChatConfig().get_supported_openai_params(model="MiniMax-M3")
    assert "reasoning_effort" not in _sent_body("MiniMax-M3", minimax_request_mock, "low")

    with pytest.raises(litellm.UnsupportedParamsError, match="reasoning_effort"):
        _sent_body("MiniMax-M3", minimax_request_mock, "low", drop_params=False)
    assert minimax_request_mock.call_count == 1


class _StubLogging:
    """Stands in for litellm's Logging so the response transform can run."""

    def post_call(self, *args: object, **kwargs: object) -> None:
        return None


def _chat_response(body: dict) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json=body,
        request=httpx.Request("POST", "https://api.minimax.io/v1/chat/completions"),
    )


@pytest.mark.parametrize(
    ("status_code", "expected_exception", "expected_http_status"),
    [
        pytest.param(1004, AuthenticationError, 401, id="auth-failure"),
        pytest.param(1002, RateLimitError, 429, id="rate-limit"),
        pytest.param(2013, BadRequestError, 400, id="invalid-params"),
    ],
)
def test_minimax_error_envelope_in_a_200_response_raises_a_classified_exception(
    status_code: int, expected_exception: type, expected_http_status: int
) -> None:
    """MiniMax reports failures as a 200 whose body carries base_resp.status_code."""
    config = MinimaxChatConfig()
    response = _chat_response({"base_resp": {"status_code": status_code, "status_msg": "upstream said no"}})

    with pytest.raises(expected_exception) as exc_info:
        config.transform_response(
            model="MiniMax-M3",
            raw_response=response,
            model_response=litellm.ModelResponse(),
            logging_obj=_StubLogging(),  # pyright: ignore[reportArgumentType]  # duck-typed to litellm's Logging
            request_data={},
            messages=[{"role": "user", "content": "hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key="sk-test",
            json_mode=False,
        )

    assert exc_info.value.status_code == expected_http_status


def test_minimax_successful_response_with_zero_base_resp_is_parsed() -> None:
    """A 200 carrying base_resp.status_code == 0 is a success, not an error envelope."""
    config = MinimaxChatConfig()
    response = _chat_response(
        {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "MiniMax-M3",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "base_resp": {"status_code": 0, "status_msg": ""},
        }
    )

    result = config.transform_response(
        model="MiniMax-M3",
        raw_response=response,
        model_response=litellm.ModelResponse(),
        logging_obj=_StubLogging(),  # pyright: ignore[reportArgumentType]  # duck-typed to litellm's Logging
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
        api_key="sk-test",
        json_mode=False,
    )

    assert result.choices[0].message.content == "hi"


@pytest.mark.parametrize("model", ["MiniMax-M4"])
def test_minimax_think_strength_is_exposed_for_the_new_reasoning_models(model: str, local_model_cost_map: None) -> None:
    info: Final = litellm.get_model_info(model, custom_llm_provider="minimax")
    assert info["supports_reasoning"] is True
    params: Final = MinimaxChatConfig().get_supported_openai_params(model=model)
    assert "reasoning_effort" in params
    assert "thinking" in params


def test_minimax_error_message_drops_control_characters_and_is_bounded() -> None:
    """The upstream status text reaches the client, so it must not forge log lines."""
    config = MinimaxChatConfig()
    response = _chat_response(
        {
            "base_resp": {
                "status_code": 2013,
                "status_msg": "bad\r\nInjected: line\n" + "x" * 1000,
            }
        }
    )

    with pytest.raises(BadRequestError) as exc_info:
        config.transform_response(
            model="MiniMax-M3",
            raw_response=response,
            model_response=litellm.ModelResponse(),
            logging_obj=_StubLogging(),  # pyright: ignore[reportArgumentType]  # duck-typed to litellm's Logging
            request_data={},
            messages=[{"role": "user", "content": "hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key="sk-test",
            json_mode=False,
        )

    message = exc_info.value.message
    assert "\n" not in message
    assert "\r" not in message
    assert len(message) < 600


def test_minimax_error_response_does_not_keep_the_upstream_credentials() -> None:
    """The upstream request still carries the caller's key, so it is dropped."""
    config = MinimaxChatConfig()
    request = httpx.Request("POST", "https://api.minimax.cn/v1/chat/completions")
    request.headers["Authorization"] = "Bearer sk-secret"
    response = httpx.Response(
        status_code=200,
        json={"base_resp": {"status_code": 1004, "status_msg": "auth failed"}},
        request=request,
    )

    with pytest.raises(AuthenticationError) as exc_info:
        config.transform_response(
            model="MiniMax-M3",
            raw_response=response,
            model_response=litellm.ModelResponse(),
            logging_obj=_StubLogging(),  # pyright: ignore[reportArgumentType]  # duck-typed to litellm's Logging
            request_data={},
            messages=[{"role": "user", "content": "hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key="sk-test",
            json_mode=False,
        )

    carried = exc_info.value.response
    assert carried is not None
    assert carried.request.headers.get("authorization") is None
