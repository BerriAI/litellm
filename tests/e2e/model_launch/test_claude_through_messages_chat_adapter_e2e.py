"""Live e2e launch case: each launched Claude model holds the suite's conversation on /v1/messages served through chat
completions.

A `bedrock/converse/` deployment is the one way /v1/messages reaches Claude through chat completions, since every other
Claude route answers /v1/messages natively. That path rebuilds Claude's signed thinking blocks from chat chunks, or from
the whole chat message when the stream is off, so a model that writes its blocks in a new order can break the replay."""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, Stock, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import MESSAGES, MESSAGES_STREAM, Leg, claude_on_bedrock, launch, launches
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CHAT_ADAPTER_ROUTES: Final = MappingProxyType[LaunchRoute, LaunchRoute]({"bedrock": "bedrock_converse"})


def _holds_through_the_chat_adapter(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, CHAT_ADAPTER_ROUTES[provider_route])
    assert_agent_finishes(lambda: deployment.hold(leg, SUITE_TURNS, Stock.uniform()))


class TestClaudeThroughTheMessagesChatAdapter:
    """Each Claude launch listed on bedrock, sent through the converse twin of that route, so a pull request that
    launches the model selects this case with the same `-k "[<model>-bedrock]"` as its other bedrock cases."""

    @launches(MESSAGES_STREAM, where=claude_on_bedrock)
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_through_the_chat_adapter(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)

    @launches(MESSAGES, where=claude_on_bedrock)
    def test_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_through_the_chat_adapter(proxy, resources, sdk, model, provider_route, MESSAGES)
