"""Live e2e launch case: the suite's conversation through a deployment whose upstream is another LiteLLM proxy.

A `litellm_proxy/` deployment, or an `openai/` one whose api_base is LiteLLM, sends each turn on to a second proxy that
serves the launch model, and rebuilds the reply's thinking, text and tool calls from what that proxy returns. That
rebuild was written against how the models of its day order their blocks, so a new model can break it on a later
turn."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
from e2e_config import PROXY_BASE_URL, unique_marker
from e2e_metadata import Provider
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, Stock, Transcript, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    MESSAGES_STREAM,
    Launch,
    Leg,
    anthropic_models,
    claude_on_bedrock,
    launches,
    register,
)
from models import LiteLLMParamsBody
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


def _hop_inner_routes(model: str, provider_route: LaunchRoute) -> bool:
    return anthropic_models(model, provider_route) and provider_route in {"anthropic", "bedrock"}


def _register_params(proxy: ProxyClient, resources: ResourceManager, name: str, params: LiteLLMParamsBody) -> str:
    model_id: Final = proxy.create_model(name, params)
    resources.defer(lambda: proxy.delete_model(model_id))
    return model_id


def _hold_behind(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    hop: Callable[[str, str], LiteLLMParamsBody],
    leg: Leg,
) -> Transcript:
    """Holds the conversation on a deployment whose upstream is this same LiteLLM proxy, serving the launch model under
    another name. Each attempt registers new names, because the hop does not pass the client's `cache: no-cache` on to
    the second proxy, so a retry on the same names would get the earlier attempt's cached turns back."""
    inner: Final = register(proxy, resources, model, provider_route)
    name: Final = f"e2e-model-launch-{unique_marker()}"
    _ = _register_params(proxy, resources, name, hop(inner, resources.key()))
    return Launch(sdk, resources.key(), name).hold(leg, SUITE_TURNS, Stock.uniform())


def _litellm_proxy_hop(inner: str, key: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(model=f"litellm_proxy/{inner}", api_base=PROXY_BASE_URL, api_key=key)


def _openai_base_hop(inner: str, key: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(model=f"openai/{inner}", api_base=f"{PROXY_BASE_URL}/v1", api_key=key)


class TestThroughAnotherLiteLLMProxy:
    """A `litellm_proxy/` deployment sends each turn on to a second LiteLLM proxy, which serves the launch model.

    Chat runs on bedrock only: through two hops an Anthropic upstream's forwarded response headers pass 4 KB, which the
    stack's nginx answers with 502 before the conversation starts."""

    @launches(CHAT_STREAM, where=claude_on_bedrock, through=(Provider.LITELLM_PROXY,))
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _litellm_proxy_hop, CHAT_STREAM)
        )

    @launches(CHAT, where=claude_on_bedrock, through=(Provider.LITELLM_PROXY,))
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _litellm_proxy_hop, CHAT)
        )

    @launches(MESSAGES_STREAM, where=_hop_inner_routes, through=(Provider.LITELLM_PROXY,))
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _litellm_proxy_hop, MESSAGES_STREAM)
        )


class TestThroughAnOpenAIDeploymentServedByLiteLLM:
    """An `openai/` deployment whose api_base is another LiteLLM proxy keeps the reply fields api.openai.com drops.

    It runs on bedrock only, for the same forwarded header size as the `litellm_proxy/` chat legs."""

    @launches(CHAT_STREAM, where=claude_on_bedrock, through=(Provider.OPENAI,))
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _openai_base_hop, CHAT_STREAM)
        )

    @launches(CHAT, where=claude_on_bedrock, through=(Provider.OPENAI,))
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _openai_base_hop, CHAT)
        )
