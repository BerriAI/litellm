"""Live e2e launch case: reasoning the client cannot read, replayed on every later turn.

On openai/ the Responses conversation asks for reasoning with no summary, so its reasoning items carry only encrypted
content, and /v1/messages turns those items into thinking blocks with no text. Claude is left out: on 2026-12-30 Claude
Opus 5.6 returned no `redacted_thinking` for the test string in Anthropic's extended thinking guide, on the Anthropic
API and on Bedrock, and Claude Sonnet 5.6 on Bedrock refused the prompt, so no Claude leg could write the shape."""

from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, Stock, Transcript, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    Leg,
    launch,
    launches,
    openai_models,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


def _unsummarized_reasoning(transcript: Transcript) -> str | None:
    replies: Final = tuple(reply for turn in transcript.turns for reply in turn)
    thinking: Final = tuple(block for reply in replies for block in reply.thinking)
    if not any(reply.thinking for reply in replies[:-1]):
        return "the model returned no reasoning before its last reply, so none was sent back"
    summarized: Final = sum(1 for block in thinking if block.summarized)
    return None if not summarized else f"{summarized} of {len(thinking)} reasoning blocks carried summary text"


def _holds_unsummarized_reasoning(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    assert_agent_finishes(
        lambda: deployment.hold(leg, SUITE_TURNS, Stock.uniform(), summary=False), _unsummarized_reasoning
    )


class TestUnsummarizedReasoning:
    @launches(RESPONSES_STREAM, where=openai_models)
    def test_unsummarized_reasoning_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_unsummarized_reasoning(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES, where=openai_models)
    def test_unsummarized_reasoning_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_unsummarized_reasoning(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID, where=openai_models)
    def test_unsummarized_reasoning_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_unsummarized_reasoning(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(MESSAGES_STREAM, where=openai_models)
    def test_unsummarized_reasoning_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_unsummarized_reasoning(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
