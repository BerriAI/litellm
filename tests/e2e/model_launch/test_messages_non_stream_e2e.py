"""Live e2e launch case: the suite's conversation on /v1/messages with stream off.

The non-stream response is built by a different translation from the stream, so every route runs it. On openai/ a
variant sends `stop_sequences` and budget thinking, which moves the request from the Responses adapter to the chat
adapter and the OpenAI chat bridge."""

from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    PLAIN_MESSAGES_CLIENT,
    SUITE_TURNS,
    MessagesClient,
    Stock,
    assert_agent_finishes,
)
from model_launch.launch_models import LaunchRoute
from model_launch.legs import MESSAGES, launch, launches, openai_models
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CHAT_ADAPTER: Final = MessagesClient(thinking="enabled", stop_sequences=("</done>",))


def _holds_non_stream_messages(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    messages_client: MessagesClient = PLAIN_MESSAGES_CLIENT,
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    assert_agent_finishes(
        lambda: deployment.hold(MESSAGES, SUITE_TURNS, Stock.uniform(), messages_client=messages_client)
    )


class TestMessagesNonStream:
    @launches(MESSAGES)
    def test_messages_non_stream_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_non_stream_messages(proxy, resources, sdk, model, provider_route)

    @launches(MESSAGES, where=openai_models)
    def test_messages_non_stream_conversation_through_the_chat_adapter(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_non_stream_messages(proxy, resources, sdk, model, provider_route, CHAT_ADAPTER)
