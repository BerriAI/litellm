"""
Integration tests for async_post_call_response_headers_hook.

Tests verify that CustomLogger callbacks can inject custom HTTP response headers
into success (streaming and non-streaming) and failure responses.
"""

import pytest
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any, Dict, Final, Optional
from unittest.mock import patch


import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, Patch, on
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging


class HeaderInjectorLogger(CustomLogger):
    """Logger that injects custom headers into responses."""

    def __init__(self, headers: Optional[Dict[str, str]] = None):
        self.headers = headers
        self.called = False
        self.received_response = None
        self.received_data = None

    async def async_post_call_response_headers_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
        request_headers: Optional[Dict[str, str]] = None,
    ) -> Optional[Dict[str, str]]:
        self.called = True
        self.received_response = response
        self.received_data = data
        return self.headers


@pytest.mark.asyncio
async def test_response_headers_hook_returns_headers():
    """Test that the hook returns headers from a single callback."""
    injector = HeaderInjectorLogger(headers={"x-custom-id": "abc123"})

    with patch("litellm.callbacks", [injector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        result = await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response={"id": "resp-1"},
        )

        assert injector.called is True
        assert result == {"x-custom-id": "abc123"}


@pytest.mark.asyncio
async def test_response_headers_hook_returns_none():
    """Test that returning None results in empty headers dict."""
    injector = HeaderInjectorLogger(headers=None)

    with patch("litellm.callbacks", [injector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        result = await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response={"id": "resp-1"},
        )

        assert injector.called is True
        assert result == {}


@pytest.mark.asyncio
async def test_response_headers_hook_multiple_callbacks_merge():
    """Test that headers from multiple callbacks are merged."""
    injector1 = HeaderInjectorLogger(headers={"x-header-a": "value-a"})
    injector2 = HeaderInjectorLogger(headers={"x-header-b": "value-b"})

    with patch("litellm.callbacks", [injector1, injector2]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        result = await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=None,
        )

        assert injector1.called is True
        assert injector2.called is True
        assert result == {"x-header-a": "value-a", "x-header-b": "value-b"}


@pytest.mark.asyncio
async def test_response_headers_hook_later_callback_overrides():
    """Test that later callbacks override earlier ones for the same header key."""
    injector1 = HeaderInjectorLogger(headers={"x-request-id": "first"})
    injector2 = HeaderInjectorLogger(headers={"x-request-id": "second"})

    with patch("litellm.callbacks", [injector1, injector2]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        result = await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=None,
        )

        assert result == {"x-request-id": "second"}


class _V2Headers(CustomLoggerV2):
    """Merges its headers and records the headers earlier callbacks returned."""

    def __init__(self, headers: Mapping[str, object]) -> None:
        self.headers: Final = headers
        self.seen: Final[list[dict[str, object]]] = []

    @on(Hook.response_headers, reads={Field.response_headers}, writes={Field.response_headers})
    async def response_headers(self, view: object, ctx: CallContext[object]) -> Patch:
        self.seen.append(dict(view.response_headers))
        return Patch().merge(Field.response_headers, self.headers)


class _Tier(str, Enum):
    PRIORITY = "priority"


async def _hook_result(monkeypatch: pytest.MonkeyPatch, *callbacks: object) -> Mapping[str, str]:
    monkeypatch.setattr(litellm, "callbacks", list(callbacks))
    return await ProxyLogging(user_api_key_cache=DualCache()).post_call_response_headers_hook(
        data={"model": "test-model"}, user_api_key_dict=UserAPIKeyAuth(api_key="test-key"), response=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned", "sent"),
    [
        pytest.param({"x-count": 5}, {"x-count": "5"}, id="int"),
        pytest.param({"x-list": ["a", "b"]}, {"x-list": "['a', 'b']"}, id="list"),
        pytest.param({"x-none": None}, {"x-none": "None"}, id="none"),
        pytest.param({"x-latin": "caf\u00e9"}, {"x-latin": "caf\u00e9"}, id="latin-1"),
        pytest.param({"x-split": "a\r\nset-cookie: b=1", "x-ok": "1"}, {"x-ok": "1"}, id="line-break-dropped"),
        pytest.param({"x-cjk": "\u4e2d", "x-ok": "1"}, {"x-ok": "1"}, id="unencodable-dropped"),
        pytest.param({5: "a", b"x-bytes": "b", "x-ok": "1"}, {"x-ok": "1"}, id="non-string-names-dropped"),
        pytest.param(
            {"Set-Cookie": "a=1", "set-cookie": "b=2"},
            {"Set-Cookie": "a=1", "set-cookie": "b=2"},
            id="two-cookies-kept",
        ),
        pytest.param({"x-padded": " \tgold "}, {"x-padded": "gold"}, id="outer-spaces-trimmed"),
        pytest.param({"x-tier": _Tier.PRIORITY}, {"x-tier": "priority"}, id="string-enum"),
        pytest.param({"x-quota-openai/gpt-4o": "5"}, {"x-quota-openai/gpt-4o": "5"}, id="model-name-in-header-name"),
        pytest.param({"x-a\r\nset-cookie": "b=1", "x-ok": "1"}, {"x-ok": "1"}, id="line-break-in-name-dropped"),
        pytest.param({"X-Once": "1", "x-once": "2"}, {"x-once": "2"}, id="one-callback-two-spellings"),
    ],
)
async def test_response_headers_hook_returns_only_headers_a_response_can_send(
    monkeypatch: pytest.MonkeyPatch, returned: dict[str, object], sent: dict[str, str]
) -> None:
    assert await _hook_result(monkeypatch, HeaderInjectorLogger(headers=returned)) == sent


@pytest.mark.asyncio
async def test_response_headers_hook_reads_an_iterator_of_pairs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs: Final = iter([("x-pair", "1")])
    assert await _hook_result(monkeypatch, HeaderInjectorLogger(headers=pairs)) == {"x-pair": "1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("middle", [HeaderInjectorLogger, _V2Headers], ids=["legacy", "v2"])
async def test_response_headers_hook_later_callback_wins_across_spellings(
    monkeypatch: pytest.MonkeyPatch, middle: Callable[[dict[str, str]], object]
) -> None:
    first: Final = HeaderInjectorLogger(headers={"Retry-After": "20"})
    second: Final = middle({"retry-after": "60"})
    third: Final = HeaderInjectorLogger(headers={"Retry-After": "10"})

    assert await _hook_result(monkeypatch, first, second) == {"retry-after": "60"}
    assert await _hook_result(monkeypatch, first, second, third) == {"retry-after": "10"}
    assert await _hook_result(monkeypatch, second, first, second) == {"retry-after": "60"}


@pytest.mark.asyncio
async def test_response_headers_hook_shows_later_callbacks_the_headers_as_they_were_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader: Final = _V2Headers({})
    _ = await _hook_result(monkeypatch, HeaderInjectorLogger(headers={"X-Count": 5}), reader)
    assert reader.seen == [{"X-Count": 5}]


@pytest.mark.asyncio
async def test_response_headers_hook_receives_response_on_success():
    """Test that the hook receives the response object on success."""
    injector = HeaderInjectorLogger(headers={"x-ok": "1"})
    mock_response = {"id": "resp-success", "choices": []}

    with patch("litellm.callbacks", [injector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=mock_response,
        )

        assert injector.received_response is mock_response


@pytest.mark.asyncio
async def test_response_headers_hook_receives_none_response_on_failure():
    """Test that the hook receives None response for failure cases."""
    injector = HeaderInjectorLogger(headers={"x-error-id": "err-1"})

    with patch("litellm.callbacks", [injector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=None,
        )

        assert injector.received_response is None


@pytest.mark.asyncio
async def test_response_headers_hook_no_callbacks():
    """Test that no callbacks results in empty headers."""
    with patch("litellm.callbacks", []):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        result = await proxy_logging.post_call_response_headers_hook(
            data={"model": "test-model"},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=None,
        )

        assert result == {}


@pytest.mark.asyncio
async def test_default_hook_returns_none():
    """Test that the base CustomLogger hook returns None by default."""
    logger = CustomLogger()
    result = await logger.async_post_call_response_headers_hook(
        data={},
        user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        response=None,
    )
    assert result is None


# --- Tests for litellm_call_info parameter ---


class CallInfoInspectorLogger(CustomLogger):
    """Logger that captures litellm_call_info for inspection."""

    def __init__(self):
        self.called = False
        self.received_call_info = None

    async def async_post_call_response_headers_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
        request_headers: Optional[Dict[str, str]] = None,
        litellm_call_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, str]]:
        self.called = True
        self.received_call_info = litellm_call_info
        return None


@pytest.mark.asyncio
async def test_litellm_call_info_from_hidden_params():
    """Test that litellm_call_info is built from response._hidden_params."""
    inspector = CallInfoInspectorLogger()

    class MockResponse:
        _hidden_params = {
            "custom_llm_provider": "openai",
            "api_base": "https://api.openai.com",
            "model_id": "model-abc",
        }

    with patch("litellm.callbacks", [inspector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={
                "model": "gpt-4",
                "metadata": {"model_info": {"id": "model-abc", "provider": "HubSpot"}},
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=MockResponse(),
        )

        assert inspector.called is True
        assert inspector.received_call_info is not None
        assert inspector.received_call_info["custom_llm_provider"] == "openai"
        assert inspector.received_call_info["api_base"] == "https://api.openai.com"
        assert inspector.received_call_info["model_id"] == "model-abc"
        assert inspector.received_call_info["model_info"]["provider"] == "HubSpot"


@pytest.mark.asyncio
async def test_litellm_call_info_from_litellm_metadata():
    """Test that litellm_call_info finds model_info under litellm_metadata (responses API path)."""
    inspector = CallInfoInspectorLogger()

    class MockResponse:
        _hidden_params = {
            "custom_llm_provider": "azure",
            "api_base": "https://east.openai.azure.com",
            "model_id": "deploy-xyz",
        }

    with patch("litellm.callbacks", [inspector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={
                "model": "gpt-4",
                "litellm_metadata": {"model_info": {"id": "deploy-xyz"}},
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=MockResponse(),
        )

        assert inspector.received_call_info["model_info"]["id"] == "deploy-xyz"
        assert inspector.received_call_info["custom_llm_provider"] == "azure"


@pytest.mark.asyncio
async def test_litellm_call_info_with_none_response():
    """Test that litellm_call_info handles None response (failure path)."""
    inspector = CallInfoInspectorLogger()

    with patch("litellm.callbacks", [inspector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={"model": "gpt-4", "metadata": {}},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=None,
        )

        assert inspector.called is True
        assert inspector.received_call_info is not None
        assert inspector.received_call_info["custom_llm_provider"] is None
        assert inspector.received_call_info["model_info"] == {}


@pytest.mark.asyncio
async def test_litellm_call_info_backwards_compatible():
    """Test that existing callbacks without litellm_call_info parameter still work."""
    # HeaderInjectorLogger doesn't accept litellm_call_info — must not crash
    injector = HeaderInjectorLogger(headers={"x-test": "1"})

    class MockResponse:
        _hidden_params = {
            "custom_llm_provider": "openai",
            "api_base": "https://api.openai.com",
            "model_id": "m1",
        }

    with patch("litellm.callbacks", [injector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        result = await proxy_logging.post_call_response_headers_hook(
            data={"model": "gpt-4", "metadata": {}},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=MockResponse(),
        )

        assert result == {"x-test": "1"}
        assert injector.called is True


# --- Tests for custom_llm_provider fallback (streaming response types) ---


@pytest.mark.asyncio
async def test_litellm_call_info_fallback_to_response_attribute():
    """Test that _build_litellm_call_info falls back to response.custom_llm_provider
    when _hidden_params doesn't contain it (streaming response types)."""
    inspector = CallInfoInspectorLogger()

    class MockStreamResponse:
        """Mimics CustomStreamWrapper: custom_llm_provider as attribute,
        _hidden_params without it."""

        custom_llm_provider = "bedrock"
        _hidden_params = {
            "model_id": "model-xyz",
            "api_base": "https://bedrock.us-east-1.amazonaws.com",
        }

    with patch("litellm.callbacks", [inspector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={
                "model": "claude-3",
                "metadata": {"model_info": {"id": "model-xyz"}},
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=MockStreamResponse(),
        )

        assert inspector.called is True
        assert inspector.received_call_info is not None
        assert inspector.received_call_info["custom_llm_provider"] == "bedrock"
        assert (
            inspector.received_call_info["api_base"]
            == "https://bedrock.us-east-1.amazonaws.com"
        )
        assert inspector.received_call_info["model_id"] == "model-xyz"


@pytest.mark.asyncio
async def test_litellm_call_info_fallback_no_hidden_params():
    """Test that _build_litellm_call_info works when response has no _hidden_params
    at all (LiteLLMCompletionStreamingIterator case)."""
    inspector = CallInfoInspectorLogger()

    class MockIteratorResponse:
        """Mimics LiteLLMCompletionStreamingIterator: custom_llm_provider as attribute,
        no _hidden_params attribute at all."""

        custom_llm_provider = "vertex_ai"

    with patch("litellm.callbacks", [inspector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={"model": "gemini-pro", "metadata": {}},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=MockIteratorResponse(),
        )

        assert inspector.called is True
        assert inspector.received_call_info is not None
        assert inspector.received_call_info["custom_llm_provider"] == "vertex_ai"
        assert inspector.received_call_info["api_base"] is None
        assert inspector.received_call_info["model_id"] is None


@pytest.mark.asyncio
async def test_litellm_call_info_hidden_params_takes_priority():
    """Test that _hidden_params.custom_llm_provider takes priority over
    the response attribute when both are present."""
    inspector = CallInfoInspectorLogger()

    class MockResponse:
        custom_llm_provider = "attribute_value"
        _hidden_params = {
            "custom_llm_provider": "hidden_params_value",
            "api_base": "https://example.com",
            "model_id": "m1",
        }

    with patch("litellm.callbacks", [inspector]):
        from litellm.proxy.utils import ProxyLogging
        from litellm.caching.caching import DualCache

        proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        await proxy_logging.post_call_response_headers_hook(
            data={"model": "test", "metadata": {}},
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            response=MockResponse(),
        )

        assert (
            inspector.received_call_info["custom_llm_provider"]
            == "hidden_params_value"
        )
