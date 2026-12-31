"""Live e2e launch case: two turns cut off by a small output cap, one inside thinking and one later, then a recall, on
/v1/responses.

The /v1/chat/completions and /v1/messages legs are in `test_truncated_turn_then_continue_on_chat_and_messages_e2e.py`,
split off to keep each file under the suite's 30 minute limit."""

from __future__ import annotations

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import LaunchRoute
from model_launch.legs import RESPONSES, RESPONSES_PREVIOUS_ID, RESPONSES_STREAM, launches
from model_launch.truncated_turns import assert_holds_cut_turns
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestTruncatedTurnThenContinue:
    @launches(RESPONSES_STREAM)
    def test_truncated_turn_then_continue_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_cut_turns(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES)
    def test_truncated_turn_then_continue_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_cut_turns(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID)
    def test_truncated_turn_then_continue_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_cut_turns(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)
