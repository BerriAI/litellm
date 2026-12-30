"""Live e2e: every model in `launch_models.json` holds a tool-calling conversation on every route that serves it.

A new model can break releases that already shipped, so this suite runs on the pull request that adds the model to the
cost map, against that pull request's gateway and against every release line users run. A provider that rejects the
history LiteLLM replays fails the conversation with the provider's own 4xx."""

from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, Stock, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    Leg,
    launch,
    launches,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


def _holds_the_suite_conversation(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    assert_agent_finishes(lambda: deployment.hold(leg, SUITE_TURNS, Stock.uniform()))


class TestModelLaunch:
    @launches(RESPONSES_STREAM)
    def test_streamed_responses_conversation_that_resends_its_history(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_the_suite_conversation(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES)
    def test_responses_conversation_that_resends_its_history(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_the_suite_conversation(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID)
    def test_streamed_responses_conversation_on_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_the_suite_conversation(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM)
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_the_suite_conversation(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT)
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_the_suite_conversation(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM)
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_the_suite_conversation(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
