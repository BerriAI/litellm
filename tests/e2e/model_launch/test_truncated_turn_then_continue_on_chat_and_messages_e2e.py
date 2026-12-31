"""Live e2e launch case: two turns cut off by a small output cap, one inside thinking and one later, then a recall, on
/v1/chat/completions and /v1/messages.

The /v1/responses legs are in `test_truncated_turn_then_continue_e2e.py`, split off to keep each file under the suite's
30 minute limit."""

from __future__ import annotations

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import LaunchRoute
from model_launch.legs import CHAT, CHAT_STREAM, MESSAGES_STREAM, launches
from model_launch.truncated_turns import assert_holds_cut_turns
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestTruncatedTurnThenContinueOnChatAndMessages:
    @launches(CHAT_STREAM)
    def test_truncated_turn_then_continue_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_cut_turns(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT)
    def test_truncated_turn_then_continue_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_cut_turns(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM)
    def test_truncated_turn_then_continue_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_cut_turns(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
