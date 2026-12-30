"""Live e2e: every model in `launch_models.json` holds a tool-calling conversation on every route that serves it.

A new model can break releases that already shipped, so this suite runs on the pull request that adds the model to the
cost map, against that pull request's gateway and against every release line users run. A provider that rejects the
history LiteLLM replays fails the conversation with the provider's own 4xx."""

from __future__ import annotations

from typing import Final

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    assert_agent_finishes,
    hold_chat_conversation,
    hold_messages_conversation,
    hold_responses_conversation,
)
from model_launch.launch_models import STORES_RESPONSES, LaunchRoute
from model_launch.launch_params import launches, register
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestModelLaunch:
    @launches(Route.RESPONSES, Mode.STREAM)
    def test_streamed_responses_conversation_that_resends_its_history(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=True, resend_history=True)
        )

    @launches(Route.RESPONSES, Mode.NONSTREAM)
    def test_responses_conversation_that_resends_its_history(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=False, resend_history=True)
        )

    @launches(Route.RESPONSES, Mode.STREAM, only=STORES_RESPONSES)
    def test_streamed_responses_conversation_on_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=True, resend_history=False)
        )

    @launches(Route.CHAT_COMPLETIONS, Mode.STREAM)
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(lambda: hold_chat_conversation(sdk.openai(resources.key()), name, stream=True))

    @launches(Route.CHAT_COMPLETIONS, Mode.NONSTREAM)
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(lambda: hold_chat_conversation(sdk.openai(resources.key()), name, stream=False))

    @launches(Route.MESSAGES, Mode.STREAM)
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = register(proxy, resources, model, provider_route)
        assert_agent_finishes(lambda: hold_messages_conversation(sdk.anthropic(resources.key()), name))
