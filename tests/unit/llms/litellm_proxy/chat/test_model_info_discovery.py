from collections.abc import Iterator
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.llms.litellm_proxy.chat.transformation import LiteLLMProxyChatConfig
from litellm.llms.litellm_proxy.common_utils import _catalog_cache
from litellm.utils import looks_up_model_info_at_runtime

_UPSTREAM: Final = "http://upstream-listing.test:4000"


@pytest.fixture(autouse=True)
def _fresh_discovery_cache() -> Iterator[None]:
    _catalog_cache.clear()
    yield
    _catalog_cache.clear()


def _model_info_response() -> dict[str, object]:
    return {
        "data": [
            {
                "model_name": "chat-model",
                "litellm_params": {"model": "chat-model"},
                "model_info": {
                    "id": "chat-model",
                    "mode": "chat",
                    "max_input_tokens": 4096,
                    "supports_reasoning": True,
                    "reasoning_effort_levels": ["low", "medium", "high"],
                    "supported_endpoints": ["/v1/chat/completions"],
                    "supported_openai_params": ["temperature"],
                },
            }
        ]
    }


@respx.mock
def test_look_up_model_info_maps_upstream_metadata_and_keeps_supported_endpoints() -> None:
    respx.get(f"{_UPSTREAM}/model/info", headers={"Authorization": "Bearer test-proxy-key"}).mock(
        return_value=httpx.Response(200, json=_model_info_response())
    )

    info = LiteLLMProxyChatConfig().look_up_model_info(
        model="litellm_proxy/chat-model", api_base=_UPSTREAM, api_key="test-proxy-key"
    )

    assert info is not None
    assert info["key"] == "litellm_proxy/chat-model"
    assert info["litellm_provider"] == "litellm_proxy"
    assert info["mode"] == "chat"
    assert info["max_input_tokens"] == 4096
    assert info["supports_reasoning"] is True
    assert info["reasoning_effort_levels"] == ["low", "medium", "high"]
    assert info["supported_endpoints"] == ["/v1/chat/completions"]
    assert info["input_cost_per_token"] == 0.0
    assert info["output_cost_per_token"] == 0.0


@respx.mock
def test_repeated_model_names_keep_the_first_entry_with_model_info() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"model_name": "dupe", "model_info": None},
                    {"model_name": "dupe", "model_info": {"mode": "chat", "max_input_tokens": 111}},
                    {"model_name": "dupe", "model_info": {"mode": "chat", "max_input_tokens": 222}},
                    {"model_name": "unmapped", "model_info": None},
                ]
            },
        )
    )
    config: Final = LiteLLMProxyChatConfig()

    first = config.look_up_model_info(model="dupe", api_base=_UPSTREAM, api_key="test-proxy-key")
    assert first is not None
    assert first["max_input_tokens"] == 111

    assert config.look_up_model_info(model="unmapped", api_base=_UPSTREAM, api_key="test-proxy-key") is None


@respx.mock
def test_unreachable_model_info_endpoint_returns_none() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(404, json={"error": "not found"}))

    assert (
        LiteLLMProxyChatConfig().look_up_model_info(model="chat-model", api_base=_UPSTREAM, api_key="test-proxy-key")
        is None
    )


@pytest.mark.parametrize(
    ("base_path", "info_path"),
    [
        ("", "/model/info"),
        ("/", "/model/info"),
        ("/v1", "/v1/model/info"),
        ("/v1/", "/v1/model/info"),
        ("/gateway/v1", "/gateway/v1/model/info"),
        ("/gateway/v1/", "/gateway/v1/model/info"),
    ],
)
@respx.mock
def test_model_info_discovery_preserves_the_api_base_path(base_path: str, info_path: str) -> None:
    respx.get(f"{_UPSTREAM}{info_path}").mock(return_value=httpx.Response(200, json=_model_info_response()))

    assert (
        LiteLLMProxyChatConfig().look_up_model_info(
            model="chat-model", api_base=f"{_UPSTREAM}{base_path}", api_key="test-proxy-key"
        )
        is not None
    )


def test_litellm_proxy_models_look_up_model_info_at_runtime() -> None:
    assert looks_up_model_info_at_runtime("chat-model", "litellm_proxy") is True
    assert looks_up_model_info_at_runtime("litellm_proxy/chat-model", None) is True


@respx.mock
def test_get_model_info_discovers_litellm_proxy_metadata() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(200, json=_model_info_response()))

    info = litellm.get_model_info(
        model="litellm_proxy/chat-model",
        custom_llm_provider="litellm_proxy",
        api_base=_UPSTREAM,
        api_key="test-proxy-key",
    )

    assert info["key"] == "litellm_proxy/chat-model"
    assert info["max_input_tokens"] == 4096
    assert info["reasoning_effort_levels"] == ["low", "medium", "high"]


@respx.mock
def test_discovered_metadata_never_carries_the_upstream_supported_openai_params() -> None:
    """Regression: litellm.get_model_info passes its own supported_openai_params, so an
    upstream model_info that still carries its copy made the call raise TypeError with
    "got multiple values for keyword argument"."""
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(200, json=_model_info_response()))
    info: Final = LiteLLMProxyChatConfig().look_up_model_info(
        model="chat-model",
        api_base=_UPSTREAM,
        api_key="test-proxy-key",
    )
    assert info is not None
    assert "supported_openai_params" not in info


def _no_levels_response() -> dict[str, object]:
    return {
        "data": [
            {
                "model_name": "chat-model",
                "model_info": {
                    "mode": "chat",
                    "supports_reasoning": True,
                    "supported_endpoints": ["/v1/chat/completions"],
                },
            }
        ]
    }


_MESSAGES: Final = [{"role": "user", "content": "hi"}]
_DEPLOYMENT_PARAMS: Final = {"api_base": _UPSTREAM, "api_key": "test-proxy-key"}


def test_transform_request_forwards_params_without_reasoning_effort_unchanged() -> None:
    body = LiteLLMProxyChatConfig().transform_request(
        model="chat-model",
        messages=_MESSAGES,
        optional_params={"max_tokens": 32},
        litellm_params={},
        headers={},
    )
    assert body == {"model": "chat-model", "messages": _MESSAGES, "max_tokens": 32}


@respx.mock
def test_transform_request_keeps_reasoning_effort_when_levels_are_declared() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(200, json=_model_info_response()))

    body = LiteLLMProxyChatConfig().transform_request(
        model="chat-model",
        messages=_MESSAGES,
        optional_params={"reasoning_effort": "low", "max_tokens": 32},
        litellm_params=_DEPLOYMENT_PARAMS,
        headers={},
    )
    assert body["reasoning_effort"] == "low"
    assert body["max_tokens"] == 32


@respx.mock
def test_transform_request_refuses_reasoning_effort_when_no_levels_are_declared() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(200, json=_no_levels_response()))

    with pytest.raises(UnsupportedParamsError, match="reasoning_effort"):
        LiteLLMProxyChatConfig().transform_request(
            model="chat-model",
            messages=_MESSAGES,
            optional_params={"reasoning_effort": "low", "max_tokens": 32},
            litellm_params=_DEPLOYMENT_PARAMS,
            headers={},
        )


@respx.mock
def test_transform_request_drops_reasoning_effort_when_no_levels_and_drop_params() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(200, json=_no_levels_response()))

    body = LiteLLMProxyChatConfig().transform_request(
        model="chat-model",
        messages=_MESSAGES,
        optional_params={"reasoning_effort": "low", "max_tokens": 32},
        litellm_params={**_DEPLOYMENT_PARAMS, "drop_params": True},
        headers={},
    )
    assert "reasoning_effort" not in body
    assert body["max_tokens"] == 32


@respx.mock
def test_transform_request_forwards_reasoning_effort_when_metadata_is_unavailable() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(404, json={"error": "not found"}))

    body = LiteLLMProxyChatConfig().transform_request(
        model="chat-model",
        messages=_MESSAGES,
        optional_params={"reasoning_effort": "low", "max_tokens": 32},
        litellm_params=_DEPLOYMENT_PARAMS,
        headers={},
    )
    assert body["reasoning_effort"] == "low"


@pytest.mark.asyncio
@respx.mock
async def test_async_transform_request_drops_reasoning_effort_when_no_levels_and_drop_params() -> None:
    respx.get(f"{_UPSTREAM}/model/info").mock(return_value=httpx.Response(200, json=_no_levels_response()))

    body = await LiteLLMProxyChatConfig().async_transform_request(
        model="chat-model",
        messages=_MESSAGES,
        optional_params={"reasoning_effort": "low", "max_tokens": 32},
        litellm_params={**_DEPLOYMENT_PARAMS, "drop_params": True},
        headers={},
    )
    assert "reasoning_effort" not in body
    assert body["max_tokens"] == 32
