"""Live e2e launch case: two tool calls in one reply, each answered with its own result, replayed on every later turn.

Gemini signs only the first call of a parallel step, so this is the one case that replays a partly signed step."""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

import pytest
from e2e_metadata import Capability
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    PLAIN_CHAT_CLIENT,
    SUITE_TURNS,
    ChatClient,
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
    MESSAGES,
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    Leg,
    gemini_models,
    launch,
    launches,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.PARALLEL_FUNCTION_CALLING, Capability.REASONING)

TURNS: Final = (
    Turn(
        "Think about which two warehouses to compare. Write one sentence with your plan. Then call get_inventory for "
        "Linz and for Graz in the same reply, both calls at once, without waiting for the first result."
    ),
    Turn("Which warehouse has more units? Reply with Graz's count only."),
    SUITE_TURNS[2],
    Turn("Thanks. Now tell me only the number of units get_inventory reported for Linz."),
)

STREAMED_ARGUMENTS: Final = ChatClient(
    extra_body=MappingProxyType({"toolConfig": {"functionCallingConfig": {"streamFunctionCallArguments": True}}})
)


def _called_both_at_once(transcript: Transcript) -> str | None:
    calls: Final = transcript.turns[0][0].calls
    return None if len(calls) >= 2 else f"the first reply made {len(calls)} tool calls, not two at once"


def _holds_parallel_calls(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    leg: Leg,
    chat_client: ChatClient = PLAIN_CHAT_CLIENT,
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = hold_shaped(
        lambda: deployment.hold(leg, TURNS, Stock.distinct(), chat_client=chat_client), _called_both_at_once
    )
    graz: Final = transcript.stock.units["Graz"]
    linz: Final = transcript.stock.units["Linz"]
    assert_recalls(transcript, graz, turn=1)
    assert str(linz) not in transcript.answer_to(1), (
        f"turn 2 asked for Graz's count only and gave Linz's {linz} too, so the two results may have been swapped: "
        f"{transcript.answer_to(1)!r}"
    )
    assert_recalls(transcript, linz)


class TestParallelToolCalls:
    @launches(RESPONSES_STREAM, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT_STREAM, where=gemini_models, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_chat_with_streamed_arguments(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, CHAT_STREAM, STREAMED_ARGUMENTS)

    @launches(CHAT, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)

    @launches(MESSAGES, capabilities=CAPABILITIES)
    def test_parallel_tool_calls_on_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_parallel_calls(proxy, resources, sdk, model, provider_route, MESSAGES)
