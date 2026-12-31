"""Live e2e launch case: two tool calls in one reply, each answered with its own result, replayed on every later turn,
on /v1/responses and /v1/chat/completions. The /v1/messages legs are in `test_parallel_tool_calls_on_messages_e2e.py`.

Gemini signs only the first call of a parallel step, so this is the one case that replays a partly signed step."""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import ChatClient
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    gemini_models,
    launches,
)
from model_launch.parallel_tool_calls import CAPABILITIES, assert_holds_parallel_calls
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

STREAMED_ARGUMENTS: Final = ChatClient(
    extra_body=MappingProxyType({"toolConfig": {"functionCallingConfig": {"streamFunctionCallArguments": True}}})
)


class TestParallelToolCalls:
    @launches(RESPONSES_STREAM, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT_STREAM, where=gemini_models, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_chat_with_streamed_arguments(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, CHAT_STREAM, STREAMED_ARGUMENTS)

    @launches(CHAT, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_holds_parallel_calls(proxy, resources, sdk, model, provider_route, CHAT)
