"""Live e2e: a Responses conversation chained by `previous_response_id` on every route LiteLLM bridges.

These routes have no response store of their own, so the gateway rebuilds the turns behind `previous_response_id` from
its spend logs. Spend logs cut each string at `MAX_STRING_LENGTH_PROMPT_IN_DB`, so the launch gateway raises it above
the longest thinking signature, else every Claude and Gemini turn would replay a broken signature on any model."""

from __future__ import annotations

from typing import Final

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import assert_agent_finishes, hold_responses_conversation
from model_launch.launch_models import BRIDGED_ROUTES, LaunchRoute
from model_launch.launch_params import launches, register
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestPreviousResponseId:
    @launches(Route.RESPONSES, Mode.STREAM, only=BRIDGED_ROUTES)
    def test_streamed_responses_conversation_on_previous_response_id_rebuilt_from_spend_logs(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=True, resend_history=False)
        )

    @launches(Route.RESPONSES, Mode.NONSTREAM, only=BRIDGED_ROUTES)
    def test_responses_conversation_on_previous_response_id_rebuilt_from_spend_logs(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=False, resend_history=False)
        )
