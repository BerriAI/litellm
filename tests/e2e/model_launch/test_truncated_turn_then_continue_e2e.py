"""Live e2e launch case: two turns cut off by a small output cap, one inside thinking and one later, then a recall.

A turn cut inside thinking ends on a thinking block, which on chat leaves the content empty, and a turn that needs a
long plain answer and little thought ends inside that answer, so the turns after them replay a turn the model never
finished. Both caps run in one conversation,
so the larger cap's request already replays the turn the smaller cap cut."""

from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from e2e_metadata import step
from model_launch.conversations import SUITE_TURNS, Stock, Transcript, Turn, assert_agent_finishes
from model_launch.replies import Reply, Text, Thinking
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

CAP_INSIDE_THINKING: Final = 64
CAP_INSIDE_ANSWER: Final = 640

TURNS: Final = (
    SUITE_TURNS[0],
    SUITE_TURNS[1],
    Turn(SUITE_TURNS[2].prompt, max_output_tokens=CAP_INSIDE_THINKING),
    Turn(
        "Do not call any tool. Write the numbers from one to three hundred in words, separated by commas, and nothing "
        "else.",
        max_output_tokens=CAP_INSIDE_ANSWER,
    ),
    SUITE_TURNS[3],
)

CAPPED_TURNS: Final = tuple(index for index, turn in enumerate(TURNS) if turn.capped)


def _cut_off(transcript: Transcript) -> str | None:
    uncut: Final = tuple(index + 1 for index in CAPPED_TURNS if not transcript.turns[index][-1].capped)
    return None if not uncut else f"turns {uncut} finished under their output cap, so nothing was cut off"


def _cut_inside(reply: Reply) -> str:
    match reply.blocks[-1] if reply.blocks else None:
        case Thinking():
            return "thinking"
        case Text():
            return "text"
        case _:
            return "nothing it returned"


@step("Turn {turn} stopped at its output cap, inside {reply}")
def _record(turn: int, reply: str) -> None:
    pass


def record_cut(turn: int, reply: Reply) -> None:
    _record(turn, _cut_inside(reply))


def _holds_cut_turns(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = assert_agent_finishes(lambda: deployment.hold(leg, TURNS, Stock.uniform()), _cut_off)
    for index in CAPPED_TURNS:
        record_cut(index + 1, transcript.turns[index][-1])


class TestTruncatedTurnThenContinue:
    @launches(RESPONSES_STREAM)
    def test_truncated_turn_then_continue_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cut_turns(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES)
    def test_truncated_turn_then_continue_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cut_turns(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID)
    def test_truncated_turn_then_continue_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cut_turns(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM)
    def test_truncated_turn_then_continue_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cut_turns(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT)
    def test_truncated_turn_then_continue_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cut_turns(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM)
    def test_truncated_turn_then_continue_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cut_turns(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
