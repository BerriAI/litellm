"""Live e2e launch case: a chat client that keeps only some fields of each assistant message it sends back.

One client keeps the content, the tool calls and the signed thinking blocks but drops `text_offset`, so every block's
place in the text is lost. Another drops the thinking blocks altogether, so a continued tool turn arrives with none."""

from __future__ import annotations

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import LaunchRoute
from model_launch.legs import CHAT, CHAT_STREAM, launches
from model_launch.rebuilt_history import (
    NO_TEXT_OFFSET_BUG,
    assert_rebuilt_history_holds,
    kept_fields_only,
    without_thinking_blocks,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestChatClientStripsHistory:
    @launches(CHAT_STREAM)
    def test_chat_client_keeps_fields_without_text_offset_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(
            proxy, resources, sdk, model, provider_route, CHAT_STREAM, kept_fields_only, NO_TEXT_OFFSET_BUG
        )

    @launches(CHAT)
    def test_chat_client_keeps_fields_without_text_offset_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(
            proxy, resources, sdk, model, provider_route, CHAT, kept_fields_only, NO_TEXT_OFFSET_BUG
        )

    @launches(CHAT_STREAM)
    def test_chat_client_drops_thinking_blocks_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(proxy, resources, sdk, model, provider_route, CHAT_STREAM, without_thinking_blocks)

    @launches(CHAT)
    def test_chat_client_drops_thinking_blocks_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_rebuilt_history_holds(proxy, resources, sdk, model, provider_route, CHAT, without_thinking_blocks)
