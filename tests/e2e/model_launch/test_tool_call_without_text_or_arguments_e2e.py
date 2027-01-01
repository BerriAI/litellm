"""Live e2e launch case: tool calls with no text before them, one of them to a tool that takes no arguments.

A tool-only reply carries empty text, and a call with no arguments carries `{}` or nothing, which every replay path has
to send back in a form the provider accepts."""

from __future__ import annotations

from typing import Final

import pytest
from pydantic import TypeAdapter, ValidationError
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    GET_INVENTORY,
    LIST_WAREHOUSES,
    WAREHOUSES,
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
    launch,
    launches,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

TOOLS: Final = (LIST_WAREHOUSES, GET_INVENTORY)

TURNS: Final = (
    Turn(
        "Do not write anything first. Call list_warehouses right away. Then, again without writing anything before the "
        "call, call get_inventory for the first warehouse it lists.",
        tools=TOOLS,
    ),
    Turn("Tell me only the report code and the units get_inventory reported.", tools=TOOLS),
)


_ARGUMENTS: Final = TypeAdapter(dict[str, object])


def _no_arguments(arguments: str) -> bool:
    if not arguments.strip():
        return True
    try:
        return not _ARGUMENTS.validate_json(arguments)
    except ValidationError:
        return False


def _called_without_text(transcript: Transcript) -> str | None:
    calling: Final = tuple(reply for reply in transcript.turns[0] if reply.calls)
    calls: Final = tuple(call for reply in calling for call in reply.calls)
    names: Final = frozenset(call.name for call in calls)
    if names != frozenset({LIST_WAREHOUSES.name, GET_INVENTORY.name}):
        return f"turn 1 called {sorted(names)}, not list_warehouses and get_inventory"
    given: Final = tuple(
        call.arguments for call in calls if call.name == LIST_WAREHOUSES.name and not _no_arguments(call.arguments)
    )
    if given:
        return f"the model gave list_warehouses arguments it does not take: {given!r}"
    texts: Final = tuple(text for reply in calling if (text := reply.text_before_first_call().strip()))
    return None if not texts else f"the model wrote text before a call: {texts!r}"


def _holds_calls_without_text(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = hold_shaped(lambda: deployment.hold(leg, TURNS, Stock.distinct()), _called_without_text)
    assert_recalls(transcript, transcript.stock.code)
    assert_recalls(transcript, transcript.stock.units[WAREHOUSES[0]])


class TestToolCallWithoutTextOrArguments:
    @launches(RESPONSES_STREAM)
    def test_tool_call_without_text_or_arguments_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_calls_without_text(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES)
    def test_tool_call_without_text_or_arguments_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_calls_without_text(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID)
    def test_tool_call_without_text_or_arguments_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_calls_without_text(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM)
    def test_tool_call_without_text_or_arguments_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_calls_without_text(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT)
    def test_tool_call_without_text_or_arguments_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_calls_without_text(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM)
    def test_tool_call_without_text_or_arguments_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_calls_without_text(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
