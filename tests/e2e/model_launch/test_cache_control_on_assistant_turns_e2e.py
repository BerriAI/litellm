"""Live e2e launch case: the request shape Claude Code sends, a cache breakpoint on the newest assistant message and on
the newest user message of every request.

On chat that turns the assistant's content into a list of parts, which has to go back with its thinking blocks in
place, and the breakpoint has to stay ahead of thinking written after text."""

from __future__ import annotations

from typing import Final

import pytest
from e2e_metadata import Capability
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    SUITE_TURNS,
    ChatClient,
    MessagesClient,
    Stock,
    Transcript,
    assert_agent_finishes,
)
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute
from model_launch.legs import CHAT, CHAT_STREAM, MESSAGES_STREAM, Leg, launch, launches
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.PROMPT_CACHING, Capability.REASONING)

CACHING_CHAT_CLIENT: Final = ChatClient(cache_control=True)
CACHING_MESSAGES_CLIENT: Final = MessagesClient(cache_control=True)


def _read_the_cache(transcript: Transcript) -> str | None:
    cached: Final = max(reply.cached_input_tokens for reply in transcript.turns[-1])
    return None if cached else "turn 4 read no input tokens from the prompt cache"


def _holds_cached_conversation(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = assert_agent_finishes(
        lambda: deployment.hold(
            leg,
            SUITE_TURNS,
            Stock.uniform(),
            chat_client=CACHING_CHAT_CLIENT,
            messages_client=CACHING_MESSAGES_CLIENT,
        )
    )
    if LAUNCH_MODELS.family(model) == "anthropic":
        missing: Final = _read_the_cache(transcript)
        assert missing is None, f"{missing}, so the breakpoints never reached Anthropic's cache"


class TestCacheControlOnAssistantTurns:
    @launches(CHAT_STREAM, capabilities=CAPABILITIES)
    def test_cache_control_on_assistant_turns_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cached_conversation(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT, capabilities=CAPABILITIES)
    def test_cache_control_on_assistant_turns_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cached_conversation(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM, capabilities=CAPABILITIES)
    def test_cache_control_on_assistant_turns_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cached_conversation(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
