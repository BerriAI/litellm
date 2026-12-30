"""Live e2e: a conversation started on the previous release keeps going after the gateway is upgraded.

Releases before #60994 wrote no `text_offset` on a thinking block and returned one reasoning item ahead of the text, so a
client that kept its history across the upgrade replays turns this release no longer writes. Each case holds three turns,
rewrites them that way with their real signatures, and holds two more on this gateway."""

from __future__ import annotations

from typing import Final

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import BRIDGED_ROUTES, LAUNCH_MODELS, LaunchRoute
from model_launch.launch_params import launches, register
from model_launch.replayed_history import (
    assert_upgraded_conversation_continues,
    continue_chat_conversation_from_previous_release,
    continue_responses_conversation_from_previous_release,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


def _known_gap(model: str, _provider_route: LaunchRoute) -> str | None:
    return (
        "a tool turn written before #60994 carries no text_offset, so its thinking goes back ahead of its text and a "
        "Claude model that binds thinking blocks answers 400"
        if model in LAUNCH_MODELS.thinks_after_text
        else None
    )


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
