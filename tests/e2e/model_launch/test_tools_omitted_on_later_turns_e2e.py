"""Live e2e launch case: the suite's conversation with no tools on its last two turns, as clients send it once the user
turns tools off, while the history still holds the earlier tool calls and results.

Claude is left out of /v1/messages, where the client's own request reaches Anthropic unchanged: Claude 5.6 binds each
signed thinking block to the tools it was written with, so Anthropic itself answers 400 "The `tools` list differs from
the one this block was created with" to that request, whatever the gateway does."""

from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, Stock, Turn, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    KnownBug,
    Leg,
    anthropic_models,
    launch,
    launches,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

TURNS: Final = (
    SUITE_TURNS[0],
    SUITE_TURNS[1],
    Turn(SUITE_TURNS[2].prompt, tools=()),
    Turn(SUITE_TURNS[3].prompt, tools=()),
)


TOOLS_DROPPED_BUG: Final = KnownBug(
    anthropic_models,
    "LiteLLM sends Claude's signed thinking back with a different tools list once a chat or Responses client stops "
    "sending tools, and Claude 5.6 refuses a block whose tools list changed",
    ("bound to a different conversation", "`tools` list"),
)


def _not_anthropic(model: str, provider_route: LaunchRoute) -> bool:
    return not anthropic_models(model, provider_route)


def _holds_conversation_without_tools(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route, TOOLS_DROPPED_BUG)
    assert_agent_finishes(lambda: deployment.hold(leg, TURNS, Stock.uniform()))


class TestToolsOmittedOnLaterTurns:
    @launches(RESPONSES_STREAM)
    def test_tools_omitted_on_later_turns_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_conversation_without_tools(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES)
    def test_tools_omitted_on_later_turns_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_conversation_without_tools(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID)
    def test_tools_omitted_on_later_turns_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_conversation_without_tools(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM)
    def test_tools_omitted_on_later_turns_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_conversation_without_tools(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT)
    def test_tools_omitted_on_later_turns_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_conversation_without_tools(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM, where=_not_anthropic)
    def test_tools_omitted_on_later_turns_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_conversation_without_tools(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
