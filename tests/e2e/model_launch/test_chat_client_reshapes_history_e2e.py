"""Live e2e launch case: a chat client that sends each assistant message back in another valid shape.

One client sends the content as a list of text parts. Another splits a tool turn into a text-only assistant message
followed by an assistant message that holds only the tool calls, so LiteLLM has to merge the two back into one turn."""

from __future__ import annotations

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import LaunchRoute
from model_launch.legs import CHAT, CHAT_STREAM, launches
from model_launch.rebuilt_history import (
    CONTENT_PARTS_BUG,
    assert_rebuilt_history_holds,
    content_as_parts,
    split_tool_turn,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestChatClientReshapesHistory:
    @launches(CHAT_STREAM)
    def test_chat_client_sends_content_as_parts_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(
            proxy, resources, sdk, model, provider_route, CHAT_STREAM, content_as_parts, CONTENT_PARTS_BUG
        )

    @launches(CHAT)
    def test_chat_client_sends_content_as_parts_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(
            proxy, resources, sdk, model, provider_route, CHAT, content_as_parts, CONTENT_PARTS_BUG
        )

    @launches(CHAT_STREAM)
    def test_chat_client_splits_tool_turn_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(proxy, resources, sdk, model, provider_route, CHAT_STREAM, split_tool_turn)

    @launches(CHAT)
    def test_chat_client_splits_tool_turn_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(proxy, resources, sdk, model, provider_route, CHAT, split_tool_turn)
