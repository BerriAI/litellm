"""Live e2e: a conversation started on the previous release keeps going after the gateway is upgraded.

Releases before #60994 wrote no `text_offset` on a thinking block and returned one reasoning item ahead of the text, and
releases before #61118 returned a Bedrock turn on /v1/messages with its thinking ahead of its text, so a client that
kept its history across the upgrade replays turns this release no longer writes. Each case holds three turns, rewrites
them that way with their real signatures, and holds two more on this gateway. The non-streamed legs are in
`test_history_from_previous_release_non_stream_e2e.py`."""

from __future__ import annotations

from typing import Final

import anthropic
import openai
import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import BRIDGED_ROUTES, LAUNCH_MODELS, LaunchRoute
from model_launch.launch_params import GatewayRelease, KnownFailure, launches, register
from model_launch.replayed_history import (
    assert_upgraded_conversation_continues,
    continue_chat_conversation_from_previous_release,
    continue_messages_conversation_from_previous_release,
    continue_responses_conversation_from_previous_release,
    misplaced_thinking_gap,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

THINKING_FIRST_MESSAGES_ROUTES: Final = frozenset[LaunchRoute]({"bedrock"})
"""The other routes returned a /v1/messages turn in the order Claude wrote it on the previous release too."""

REJECTS_THINKING_FIRST_MESSAGES_TURNS: Final[GatewayRelease] = (1, 116)
"""LTS 1.108 still takes a thinking-first Bedrock turn on /v1/messages, and 1.116 is the oldest open release that does not."""


def _known_gap(model: str, _provider_route: LaunchRoute) -> KnownFailure | None:
    return misplaced_thinking_gap(model, openai.BadRequestError)


def _known_gap_on_messages(model: str, _provider_route: LaunchRoute) -> KnownFailure | None:
    return misplaced_thinking_gap(model, anthropic.BadRequestError, REJECTS_THINKING_FIRST_MESSAGES_TURNS)


class TestHistoryFromPreviousRelease:
    @launches(Route.RESPONSES, Mode.STREAM, known_failure=_known_gap)
    def test_streamed_responses_conversation_continues_history_from_previous_release(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_upgraded_conversation_continues(
            lambda: continue_responses_conversation_from_previous_release(
                sdk.openai(resources.key()), name, stream=True, chain_last_turn=False
            ),
            needs_rewrite=model in LAUNCH_MODELS.thinks_after_text,
        )

    @launches(Route.CHAT_COMPLETIONS, Mode.STREAM, known_failure=_known_gap)
    def test_streamed_chat_conversation_continues_history_from_previous_release(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_upgraded_conversation_continues(
            lambda: continue_chat_conversation_from_previous_release(sdk.openai(resources.key()), name, stream=True),
            needs_rewrite=model in LAUNCH_MODELS.thinks_after_text,
        )

    @launches(Route.RESPONSES, Mode.STREAM, only=BRIDGED_ROUTES, known_failure=_known_gap)
    def test_streamed_responses_conversation_continues_history_from_previous_release_on_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_upgraded_conversation_continues(
            lambda: continue_responses_conversation_from_previous_release(
                sdk.openai(resources.key()), name, stream=True, chain_last_turn=True
            ),
            needs_rewrite=model in LAUNCH_MODELS.thinks_after_text,
        )

    @launches(Route.MESSAGES, Mode.STREAM, only=THINKING_FIRST_MESSAGES_ROUTES, known_failure=_known_gap_on_messages)
    def test_streamed_messages_conversation_continues_history_from_previous_release(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_upgraded_conversation_continues(
            lambda: continue_messages_conversation_from_previous_release(sdk.anthropic(resources.key()), name),
            needs_rewrite=model in LAUNCH_MODELS.thinks_after_text,
        )
