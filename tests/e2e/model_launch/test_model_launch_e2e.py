"""Live e2e: every model in `launch_models.json` holds a tool-calling conversation on every route that serves it.

A new model can break releases that already shipped, so this suite runs on the pull request that adds the model to the
cost map, against that pull request's gateway and against every release line users run. A provider that rejects the
history LiteLLM replays fails the conversation with the provider's own 4xx."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
from e2e_config import unique_marker
from e2e_metadata import Capability, Domain, Mode, Route, Subject, meta
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    Conversation,
    ModelRefused,
    hold_chat_conversation,
    hold_messages_conversation,
    hold_responses_conversation,
)
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute, deployment_params, provider_for
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

REFUSAL_ATTEMPTS: Final = 3
# On every other route LiteLLM rebuilds the turns behind previous_response_id from spend logs, which cut each string to
# MAX_STRING_LENGTH_PROMPT_IN_DB (2048 by default) and so break a long thinking signature on any model, new or old
STORES_RESPONSES: Final = frozenset[LaunchRoute]({"openai"})


def _launches(route: Route, mode: Mode, only: frozenset[LaunchRoute] | None = None) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        ("model", "provider_route"),
        [
            pytest.param(
                model,
                provider_route,
                id=f"{model}-{provider_route}",
                marks=meta(
                    Subject(
                        domain=Domain.LLM_TRANSLATION,
                        route=route,
                        providers=(provider_for(provider_route),),
                        models=(model,),
                        capabilities=(Capability.FUNCTION_CALLING, Capability.REASONING),
                        mode=mode,
                    )
                ),
            )
            for model, provider_route in LAUNCH_MODELS.launches(only)
        ],
    )


def _register(proxy: ProxyClient, resources: ResourceManager, model: str, provider_route: LaunchRoute) -> str:
    name: Final = f"e2e-model-launch-{unique_marker()}"
    model_id: Final = proxy.create_model(name, deployment_params(model, provider_route))
    resources.defer(lambda: proxy.delete_model(model_id))
    return name


def _unless_refused(hold_conversation: Callable[[], Conversation], attempts: int = REFUSAL_ATTEMPTS) -> Conversation:
    try:
        return hold_conversation()
    except ModelRefused:
        if attempts == 1:
            raise
    return _unless_refused(hold_conversation, attempts - 1)


def _assert_agent_finishes(hold_conversation: Callable[[], Conversation]) -> None:
    conversation: Final = _unless_refused(hold_conversation)
    assert conversation.tool_calls, "the model never called the tool, so no tool turn was replayed"
    assert str(conversation.units) in conversation.last_answer, (
        f"the tool returned {conversation.units} units in the first turn, and the last answer does not repeat it, so "
        f"the model lost the tool result or the earlier turns: {conversation.last_answer!r}"
    )


class TestModelLaunch:
    @_launches(Route.RESPONSES, Mode.STREAM)
    def test_streamed_responses_conversation_that_resends_its_history(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = _register(proxy, resources, model, provider_route)
        _assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=True, resend_history=True)
        )

    @_launches(Route.RESPONSES, Mode.NONSTREAM)
    def test_responses_conversation_that_resends_its_history(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = _register(proxy, resources, model, provider_route)
        _assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=False, resend_history=True)
        )

    @_launches(Route.RESPONSES, Mode.STREAM, only=STORES_RESPONSES)
    def test_streamed_responses_conversation_on_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = _register(proxy, resources, model, provider_route)
        _assert_agent_finishes(
            lambda: hold_responses_conversation(sdk.openai(resources.key()), name, stream=True, resend_history=False)
        )

    @_launches(Route.CHAT_COMPLETIONS, Mode.STREAM)
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = _register(proxy, resources, model, provider_route)
        _assert_agent_finishes(lambda: hold_chat_conversation(sdk.openai(resources.key()), name, stream=True))

    @_launches(Route.CHAT_COMPLETIONS, Mode.NONSTREAM)
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = _register(proxy, resources, model, provider_route)
        _assert_agent_finishes(lambda: hold_chat_conversation(sdk.openai(resources.key()), name, stream=False))

    @_launches(Route.MESSAGES, Mode.STREAM)
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        name: Final = _register(proxy, resources, model, provider_route)
        _assert_agent_finishes(lambda: hold_messages_conversation(sdk.anthropic(resources.key()), name))
