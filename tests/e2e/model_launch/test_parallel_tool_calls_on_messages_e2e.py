"""Live e2e launch case: two tool calls in one reply, each answered with its own result, replayed on every later turn,
on /v1/messages. Claude also runs it through the converse twin of its bedrock route, where the chat adapter rebuilds
both calls from chat completions.

The /v1/responses and /v1/chat/completions legs are in `test_parallel_tool_calls_e2e.py`, split off to keep each file
under the suite's 30 minute limit."""

from __future__ import annotations

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import LaunchRoute
from model_launch.legs import CHAT_ADAPTER_ROUTES, MESSAGES, MESSAGES_STREAM, claude_on_bedrock, launches
from model_launch.parallel_tool_calls import CAPABILITIES, assert_holds_parallel_calls
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestParallelToolCallsOnMessages:
    @launches(MESSAGES_STREAM, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)

    @launches(MESSAGES, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, MESSAGES)

    @launches(MESSAGES_STREAM, where=claude_on_bedrock, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_messages_through_the_chat_adapter(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, CHAT_ADAPTER_ROUTES[provider_route], MESSAGES_STREAM)

    @launches(MESSAGES, where=claude_on_bedrock, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_messages_through_the_chat_adapter(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, CHAT_ADAPTER_ROUTES[provider_route], MESSAGES)
