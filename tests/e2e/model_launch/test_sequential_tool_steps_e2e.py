"""Live e2e launch case: two tool calls one after the other in one user turn, with thinking between them.

Each step is its own assistant message, so Gemini must get every step's signature back and Claude every step's
thinking. A leg whose endpoint returns no reasoning to the client, like chat on openai/, can only show the two steps."""

from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    PLAIN_MESSAGES_CLIENT,
    MessagesClient,
    Stock,
    Transcript,
    Turn,
    assert_recalls,
    hold_shaped,
)
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    Leg,
    gemini_models,
    launch,
    launches,
    openai_models,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

TURNS: Final = (
    Turn(
        "Check Linz first. Only after you see its result, think about whether that is enough stock, write one sentence "
        "about it, and then check Graz. Then tell me both counts."
    ),
    Turn("Thanks. Now tell me only the Linz count."),
)

THINKING_BETWEEN_TOOLS: Final = MessagesClient(thinking="between_tools")


def _thought_between_calls(transcript: Transcript) -> str | None:
    calling: Final = tuple(reply for reply in transcript.turns[0] if reply.calls)
    if len(calling) < 2:
        return f"turn 1 called tools in {len(calling)} step, not one step after the other"
    reasoning_shown: Final = any(reply.thinking for reply in transcript.turns[0])
    if not reasoning_shown or any(reply.thinking for reply in calling[1:]):
        return None
    return "turn 1 wrote no thinking in the steps after its first call, so none sat between the calls"


def _between_tools(model: str, provider_route: LaunchRoute) -> bool:
    return gemini_models(model, provider_route) or openai_models(model, provider_route)


def _holds_sequential_steps(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    leg: Leg,
    messages_client: MessagesClient = PLAIN_MESSAGES_CLIENT,
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = hold_shaped(
        lambda: deployment.hold(leg, TURNS, Stock.distinct(), messages_client=messages_client),
        _thought_between_calls,
    )
    assert_recalls(transcript, transcript.stock.units["Linz"], turn=0)
    assert_recalls(transcript, transcript.stock.units["Graz"], turn=0)
    assert_recalls(transcript, transcript.stock.units["Linz"])


class TestSequentialToolSteps:
    @launches(RESPONSES_STREAM)
    def test_sequential_tool_steps_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES)
    def test_sequential_tool_steps_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID)
    def test_sequential_tool_steps_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM)
    def test_sequential_tool_steps_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT)
    def test_sequential_tool_steps_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM)
    def test_sequential_tool_steps_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)

    @launches(MESSAGES_STREAM, where=_between_tools)
    def test_sequential_tool_steps_on_streamed_messages_thinking_between_tools(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_sequential_steps(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM, THINKING_BETWEEN_TOOLS)
