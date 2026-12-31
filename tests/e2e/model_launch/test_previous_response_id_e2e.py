"""Live e2e: a Responses conversation chained by `previous_response_id` on every route LiteLLM bridges.

These routes have no response store of their own, so the gateway rebuilds the turns behind `previous_response_id` from
its spend logs. Spend logs cut each string at `MAX_STRING_LENGTH_PROMPT_IN_DB`, so the launch gateway raises it above
the longest thinking signature, else every Claude and Gemini turn would replay a broken signature on any model.
Releases before 1.116 rebuild a Claude 5.6 or Gemini tool turn in an order the provider rejects, and the launch build
runs these legs on every open release line, so there they are known failures."""

from __future__ import annotations

from typing import Final

import openai
import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import assert_agent_finishes, hold_responses_conversation
from model_launch.launch_models import BRIDGED_ROUTES, LAUNCH_MODELS, LaunchRoute
from model_launch.launch_params import GatewayRelease, KnownFailure, launches, register
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

REPLAYS_FROM_SPEND_LOGS_IN_ORDER: Final[GatewayRelease] = (1, 116)


def _older_release_gap(model: str, provider_route: LaunchRoute) -> KnownFailure | None:
    if provider_route == "gemini":
        return KnownFailure(
            "a release before 1.116 rebuilds a Gemini tool turn with its function call out of place, so Gemini "
            "answers 400",
            (openai.BadRequestError, AssertionError),
            "function call turn comes immediately after",
            REPLAYS_FROM_SPEND_LOGS_IN_ORDER,
        )
    if LAUNCH_MODELS.is_claude(model):
        return KnownFailure(
            "a release before 1.116 rebuilds a Claude tool turn with its thinking out of place, so Claude answers 400",
            openai.BadRequestError,
            "Invalid `signature`",
            REPLAYS_FROM_SPEND_LOGS_IN_ORDER,
        )
    if provider_route == "vertex_ai":
        return KnownFailure(
            "a release before 1.116 sometimes rebuilds a Gemini conversation on Vertex AI without its tool result",
            AssertionError,
            "lost the tool result",
            REPLAYS_FROM_SPEND_LOGS_IN_ORDER,
            intermittent=True,
        )
    return None


class TestPreviousResponseId:
    @launches(Route.RESPONSES, Mode.STREAM, only=BRIDGED_ROUTES, known_failure=_older_release_gap)
    def test_streamed_responses_conversation_on_previous_response_id_rebuilt_from_spend_logs(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=True, resend_history=False)
        )

    @launches(Route.RESPONSES, Mode.NONSTREAM, only=BRIDGED_ROUTES, known_failure=_older_release_gap)
    def test_responses_conversation_on_previous_response_id_rebuilt_from_spend_logs(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=False, resend_history=False)
        )
