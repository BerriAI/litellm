"""Live e2e: a tool-calling conversation over the `/v1/responses` WebSocket.

On a route without a native socket the gateway keeps the history behind each `previous_response_id` on the socket and
replays it over HTTP, so a model that needs its reasoning back on a tool turn fails here when that history drops it. A
client that changes model opens a socket for the new one and sends the history another model wrote in its first request."""

from __future__ import annotations

from typing import Final

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import assert_agent_finishes
from model_launch.launch_models import LAUNCH_MODELS, LAUNCH_ROUTES, LaunchRoute, Switch
from model_launch.launch_params import KnownFailure, launches, register, register_switch, switches
from model_launch.replayed_history import (
    SocketTurnRejected,
    hold_responses_websocket_conversation,
    hold_responses_websocket_conversation_on_a_new_socket,
    hold_responses_websocket_conversation_on_the_same_socket,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

NATIVE_SOCKET_ROUTES: Final = frozenset[LaunchRoute]({"openai"})
MANAGED_SOCKET_ROUTES: Final = LAUNCH_ROUTES - NATIVE_SOCKET_ROUTES
SOCKET_SWITCHES: Final = tuple(
    Switch(writer, LAUNCH_MODELS.home_route(writer), reader, LAUNCH_MODELS.home_route(reader))
    for writer, reader in LAUNCH_MODELS.cross_family_switches
)
MANAGED_SOCKET_SWITCHES: Final = tuple(
    switch for switch in SOCKET_SWITCHES if not {switch.writer_route, switch.reader_route} & NATIVE_SOCKET_ROUTES
)


def _foreign_history_on_a_native_socket(switch: Switch) -> KnownFailure | None:
    return (
        KnownFailure(
            "the native socket forwards the reasoning items another provider wrote to OpenAI, which answers 400, "
            "while HTTP drops them",
            SocketTurnRejected,
            "Missing required parameter",
        )
        if switch.reader_route in NATIVE_SOCKET_ROUTES and switch.writer_route not in NATIVE_SOCKET_ROUTES
        else None
    )


def _another_group_on_the_same_socket(_switch: Switch) -> KnownFailure:
    return KnownFailure(
        "a managed socket serves one model group, so a later response.create naming another group answers 400 until "
        "managed socket turns are routed the way HTTP requests are",
        SocketTurnRejected,
        "LLM Provider NOT provided",
    )


class TestResponsesWebSocket:
    @launches(Route.RESPONSES, Mode.WEBSOCKET, only=MANAGED_SOCKET_ROUTES)
    def test_responses_websocket_conversation_on_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(lambda: hold_responses_websocket_conversation(sdk.openai(resources.key()), name))

    @switches(Route.RESPONSES, Mode.WEBSOCKET, SOCKET_SWITCHES, known_failure=_foreign_history_on_a_native_socket)
    def test_responses_websocket_conversation_continues_on_a_socket_for_another_model(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = register_switch(proxy, resources, switch)
        assert_agent_finishes(
            lambda: hold_responses_websocket_conversation_on_a_new_socket(sdk.openai(resources.key()), writer, reader)
        )

    @switches(Route.RESPONSES, Mode.WEBSOCKET, MANAGED_SOCKET_SWITCHES, known_failure=_another_group_on_the_same_socket)
    def test_responses_websocket_conversation_switches_model_on_the_same_socket(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = register_switch(proxy, resources, switch)
        assert_agent_finishes(
            lambda: hold_responses_websocket_conversation_on_the_same_socket(
                sdk.openai(resources.key()), writer, reader
            )
        )
