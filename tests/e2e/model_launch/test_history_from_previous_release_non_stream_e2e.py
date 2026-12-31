"""Live e2e: a non-streamed conversation started on the previous release keeps going after the gateway is upgraded.

The streamed legs and the reason for the rewrite are in `test_history_from_previous_release_e2e.py`."""

from __future__ import annotations

from typing import Final

import openai
import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute
from model_launch.launch_params import KnownFailure, launches, register
from model_launch.replayed_history import (
    assert_upgraded_conversation_continues,
    continue_chat_conversation_from_previous_release,
    continue_responses_conversation_from_previous_release,
    misplaced_thinking_gap,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


def _known_gap(model: str, _provider_route: LaunchRoute) -> KnownFailure | None:
    return misplaced_thinking_gap(model, openai.BadRequestError)


class TestHistoryFromPreviousRelease:
    @launches(Route.RESPONSES, Mode.NONSTREAM, known_failure=_known_gap)
    def test_responses_conversation_continues_history_from_previous_release(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_upgraded_conversation_continues(
            lambda: continue_responses_conversation_from_previous_release(
                sdk.openai(resources.key()), name, stream=False, chain_last_turn=False
            ),
            needs_rewrite=model in LAUNCH_MODELS.thinks_after_text,
        )

    @launches(Route.CHAT_COMPLETIONS, Mode.NONSTREAM, known_failure=_known_gap)
    def test_chat_conversation_continues_history_from_previous_release(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_upgraded_conversation_continues(
            lambda: continue_chat_conversation_from_previous_release(sdk.openai(resources.key()), name, stream=False),
            needs_rewrite=model in LAUNCH_MODELS.thinks_after_text,
        )
