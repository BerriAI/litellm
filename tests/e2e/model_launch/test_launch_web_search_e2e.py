"""Live e2e: a launch model runs the provider's hosted web search and calls get_inventory in the same turn, searches
again two turns later, and still knows the get_inventory result at the end, with every search turn resent.

LiteLLM keeps Claude's search calls, results and citations in `provider_specific_fields` on chat and turns them into
`web_search_call` items on /v1/responses, rebuilds them in order on replay, and pairs Gemini's grounding invocations with
their results. Bedrock serves no hosted Claude search, and Vertex AI refuses Claude's search under this project's
organization policy, so neither has a Claude leg."""

from __future__ import annotations

from typing import Final

import openai
import pytest
from anthropic.types.beta import BetaMessage
from e2e_metadata import Capability, Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import TOOL_NAME, USER_TURNS, ConversationStalled
from model_launch.hosted_conversations import (
    CHAT_INVENTORY_TOOL,
    MESSAGES_INVENTORY_TOOL,
    RESPONSES_INVENTORY_TOOL,
    Checkpoint,
    JsonObject,
    KnownBug,
    Recall,
    ShapeNotProduced,
    Turn,
    assert_case_holds,
    chat_inventory_answer,
    fresh_units,
    hold_chat,
    hold_messages,
    hold_responses,
    launch_legs,
    messages_inventory_answer,
    provider_fields,
    register_launch,
    responses_inventory_answer,
)
from model_launch.launch_models import LaunchRoute
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from proxy_client import ProxyClient
from pydantic import TypeAdapter

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.WEB_SEARCH, Capability.REASONING)
PROMPTS: Final = (
    "Search the web for the population of Linz. When the results come back, think about them, then call "
    "get_inventory for Linz. Then answer in one sentence with both numbers and cite the page.",
    "Which website did you cite? Answer with its domain only.",
    "Search the web for the population of Graz and compare it with Linz in one sentence.",
    USER_TURNS[3],
)
CHAT_SEARCH: Final[JsonObject] = {"web_search_options": {"search_context_size": "low"}}
RESPONSES_SEARCH: Final[JsonObject] = {"type": "web_search"}
MESSAGES_SEARCH: Final[JsonObject] = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
GROUNDING_METADATA: Final = TypeAdapter(list[dict[str, object]])
CLAUDE_ROUTES: Final = frozenset[LaunchRoute]({"anthropic"})
GEMINI_ROUTES: Final = frozenset[LaunchRoute]({"gemini"})
OPENAI_ROUTES: Final = frozenset[LaunchRoute]({"openai"})
MESSAGES_CITING_ROUTES: Final = CLAUDE_ROUTES
CHAT_SEARCH_REPLAY_BUG: Final = KnownBug(
    reason=(
        "chat completions replay the thinking Claude wrote after a web search ahead of that search, so Claude answers "
        "400 for a thinking block bound to a different conversation (open fix #51789)"
    ),
    error=openai.BadRequestError,
    says="bound to a different conversation",
)
RESPONSES_SEARCH_REPLAY_BUG: Final = KnownBug(
    reason=(
        "/v1/responses replays a Claude web search turn out of the order Claude wrote it, so Claude answers 400 for a "
        "thinking block bound to a different conversation"
    ),
    error=openai.BadRequestError,
    says="bound to a different conversation",
)
GEMINI_STREAM_BUG: Final = KnownBug(
    reason=(
        "LiteLLM streams Gemini's grounding invocations as list entries with no index, so the OpenAI SDK's stream "
        "helper raises on the first search"
    ),
    error=RuntimeError,
    says="Expected list delta entry to have an `index` key",
)
OPENAI_RESPONSES_SEARCH_LOOP_BUG: Final = KnownBug(
    reason=(
        "/v1/responses to OpenAI loses the turn's web search on the resent history, so the model searches and calls "
        "get_inventory again on every request, while OpenAI direct answers after one or two"
    ),
    error=ConversationStalled,
    says="still calling tools",
)
OPENAI_MESSAGES_SEARCH_BUG: Final = KnownBug(
    reason=(
        "/v1/messages to OpenAI drops the web search turn from the resent history, so the model searches and calls "
        "get_inventory again on every request"
    ),
    error=ConversationStalled,
    says="still calling tools",
)


def _turns(tools: tuple[JsonObject, ...], extra_body: JsonObject | None = None) -> tuple[Turn, ...]:
    return tuple(Turn(prompt, tools, extra_body or {}) for prompt in PROMPTS)


def _first_turn(index: int, searched: bool, called: bool, cited: bool = True) -> None:
    if index == 0 and not (searched and called and cited):
        raise ShapeNotProduced(
            f"turn 1 showed hosted search results: {searched}, called {TOOL_NAME}: {called}, cited a page: {cited}"
        )


def _grounding_supports(reply: ChatCompletion) -> bool:
    metadata: Final = GROUNDING_METADATA.validate_python(
        (reply.model_extra or {}).get("vertex_ai_grounding_metadata") or []
    )
    return any(entry.get("groundingSupports") for entry in metadata)


def _chat_searched(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    fields: Final = tuple(provider_fields(reply) for reply in replies)
    grounded: Final = any(_grounding_supports(reply) for reply in replies)
    called: Final = any(
        call.type == "function" and call.function.name == TOOL_NAME
        for reply in replies
        for call in reply.choices[0].message.tool_calls or ()
    )
    _first_turn(index, grounded or any(field.get("citations") for field in fields), called)


def _responses_searched(index: int, replies: tuple[Response, ...]) -> None:
    types: Final = tuple(item.type for reply in replies for item in reply.output)
    _first_turn(index, "web_search_call" in types, "function_call" in types)


def _messages_searched(needs_citation: bool) -> Checkpoint[BetaMessage]:
    def check(index: int, replies: tuple[BetaMessage, ...]) -> None:
        blocks: Final = tuple(block for reply in replies for block in reply.content)
        requests: Final = sum(
            reply.usage.server_tool_use.web_search_requests
            for reply in replies
            if reply.usage.server_tool_use is not None
        )
        called: Final = any(block.type == "tool_use" and block.name == TOOL_NAME for block in blocks)
        cited: Final = not needs_citation or any(block.type == "text" and block.citations for block in blocks)
        searched: Final = requests > 0 or any(block.type == "web_search_tool_result" for block in blocks)
        _first_turn(index, searched, called, cited)

    return check


class TestHostedWebSearchWithClientTool:
    @launch_legs(
        Route.CHAT_COMPLETIONS,
        Mode.NONSTREAM,
        CLAUDE_ROUTES | GEMINI_ROUTES,
        CAPABILITIES,
        bugs={"anthropic": CHAT_SEARCH_REPLAY_BUG},
    )
    def test_chat_conversation_that_searches_the_web(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_chat(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(
        Route.CHAT_COMPLETIONS,
        Mode.STREAM,
        CLAUDE_ROUTES | GEMINI_ROUTES,
        CAPABILITIES,
        bugs={"anthropic": CHAT_SEARCH_REPLAY_BUG, "gemini": GEMINI_STREAM_BUG},
    )
    def test_streamed_chat_conversation_that_searches_the_web(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_chat(proxy, resources, sdk, model, provider_route, bug, stream=True)

    @launch_legs(
        Route.RESPONSES,
        Mode.NONSTREAM,
        CLAUDE_ROUTES | GEMINI_ROUTES | OPENAI_ROUTES,
        CAPABILITIES,
        bugs={
            "anthropic": RESPONSES_SEARCH_REPLAY_BUG,
            "openai": OPENAI_RESPONSES_SEARCH_LOOP_BUG.on_some_runs(),
        },
    )
    def test_responses_conversation_that_searches_the_web(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_responses(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(
        Route.RESPONSES,
        Mode.STREAM,
        CLAUDE_ROUTES | GEMINI_ROUTES | OPENAI_ROUTES,
        CAPABILITIES,
        bugs={"anthropic": RESPONSES_SEARCH_REPLAY_BUG, "openai": OPENAI_RESPONSES_SEARCH_LOOP_BUG.on_some_runs()},
    )
    def test_streamed_responses_conversation_that_searches_the_web(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_responses(proxy, resources, sdk, model, provider_route, bug, stream=True)

    @launch_legs(
        Route.MESSAGES,
        Mode.NONSTREAM,
        CLAUDE_ROUTES | GEMINI_ROUTES | OPENAI_ROUTES,
        CAPABILITIES,
        bugs={"openai": OPENAI_MESSAGES_SEARCH_BUG.on_some_runs()},
    )
    def test_messages_conversation_that_searches_the_web(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(
        Route.MESSAGES,
        Mode.STREAM,
        CLAUDE_ROUTES | GEMINI_ROUTES | OPENAI_ROUTES,
        CAPABILITIES,
        bugs={"openai": OPENAI_MESSAGES_SEARCH_BUG.on_some_runs()},
    )
    def test_streamed_messages_conversation_that_searches_the_web(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, stream=True)

    def _hold_chat(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
        *,
        stream: bool,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_chat(
                client,
                name,
                _turns((CHAT_INVENTORY_TOOL,), CHAT_SEARCH),
                stream=stream,
                answer=chat_inventory_answer(units),
                checkpoint=_chat_searched,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    def _hold_responses(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
        *,
        stream: bool,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_responses(
                client,
                name,
                _turns((RESPONSES_SEARCH, RESPONSES_INVENTORY_TOOL)),
                stream=stream,
                answer=responses_inventory_answer(units),
                checkpoint=_responses_searched,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    def _hold_messages(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
        *,
        stream: bool,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.anthropic(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_messages(
                client,
                name,
                _turns((MESSAGES_SEARCH, MESSAGES_INVENTORY_TOOL)),
                stream=stream,
                answer=messages_inventory_answer(units),
                checkpoint=_messages_searched(provider_route in MESSAGES_CITING_ROUTES),
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)
