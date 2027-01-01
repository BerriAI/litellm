"""Live e2e launch case: the request shape Claude Code sends, a cache breakpoint on the newest assistant message and on
the newest user message of every request.

On chat that turns the assistant's content into a list of parts, which has to go back with its thinking blocks in
place, and the breakpoint has to stay ahead of thinking written after text. Claude's chat legs share the content parts
bug of the chat client case."""

from __future__ import annotations

from types import MappingProxyType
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
from model_launch.legs import CHAT, CHAT_STREAM, MESSAGES_STREAM, KnownBug, Leg, launch, launches
from model_launch.rebuilt_history import CONTENT_PARTS_BUG
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.PROMPT_CACHING, Capability.REASONING)

UNREAD_CACHE_ROUTES: Final = MappingProxyType[LaunchRoute, str](
    {
        "vertex_ai": "Vertex AI wrote the prompt cache on every request of Claude 5.6 on chat and /v1/messages but read "
        "none of it back on turn 4 on some runs, while Azure AI and Bedrock read the same conversation back every time "
        "(2026-12-30, cause not yet known)"
    }
)

CACHING_CHAT_CLIENT: Final = ChatClient(cache_control=True)
CACHING_MESSAGES_CLIENT: Final = MessagesClient(cache_control=True)


def _wrote_the_cache(transcript: Transcript) -> bool:
    return any(reply.cache_write_tokens for replies in transcript.turns for reply in replies)


def _read_the_cache(transcript: Transcript) -> str | None:
    if any(reply.cached_input_tokens for reply in transcript.turns[-1]):
        return None
    sent: Final = ", ".join(str(reply.input_tokens) for reply in transcript.turns[-1])
    written: Final = ", ".join(str(reply.cache_write_tokens) for replies in transcript.turns for reply in replies)
    return f"turn 4 read none of its {sent} input tokens from the prompt cache (cache writes per request: {written})"


def _holds_cached_conversation(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    leg: Leg,
    known_bug: KnownBug | None = None,
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route, known_bug)
    transcript: Final = assert_agent_finishes(
        lambda: deployment.hold(
            leg,
            SUITE_TURNS,
            Stock.uniform(),
            chat_client=CACHING_CHAT_CLIENT,
            messages_client=CACHING_MESSAGES_CLIENT,
        )
    )
    if LAUNCH_MODELS.family(model) != "anthropic":
        return
    missing: Final = _read_the_cache(transcript)
    if missing is not None and provider_route in UNREAD_CACHE_ROUTES and _wrote_the_cache(transcript):
        pytest.xfail(f"{UNREAD_CACHE_ROUTES[provider_route]}: {missing}")
    assert missing is None, f"{missing}, so the breakpoints never reached Anthropic's cache"


class TestCacheControlOnAssistantTurns:
    @launches(CHAT_STREAM, capabilities=CAPABILITIES)
    def test_cache_control_on_assistant_turns_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cached_conversation(proxy, resources, sdk, model, provider_route, CHAT_STREAM, CONTENT_PARTS_BUG)

    @launches(CHAT, capabilities=CAPABILITIES)
    def test_cache_control_on_assistant_turns_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cached_conversation(proxy, resources, sdk, model, provider_route, CHAT, CONTENT_PARTS_BUG)

    @launches(MESSAGES_STREAM, capabilities=CAPABILITIES)
    def test_cache_control_on_assistant_turns_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_cached_conversation(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
