"""Live e2e: a launch model finds get_inventory among 40 deferred tools with the provider's tool search, calls it, and
still knows its result on the next turn, when the tool list no longer holds get_inventory.

LiteLLM rebuilds the search call and its result from the chat message on replay, drops search results that name a tool
the request no longer sends, and replays Claude Code's ToolSearch on OpenAI as a native search. The Bedrock Invoke leg,
which needs the tool search beta on a history that holds a search result, is skipped while its bug fires on some runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import openai
import pytest
from anthropic.types.beta import BetaMessage, BetaToolUseBlock
from e2e_metadata import Capability, Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import TOOL_NAME, TOOL_SCHEMA
from model_launch.hosted_conversations import (
    CLAUDE_MODELS,
    JsonObject,
    KnownBug,
    Recall,
    ShapeNotProduced,
    Turn,
    assert_case_holds,
    fresh_units,
    hold_chat,
    hold_messages,
    hold_responses,
    inventory_output,
    provider_fields,
    register,
    register_launch,
    chat_inventory_answer,
    responses_inventory_answer,
    launch_legs,
)
from model_launch.launch_models import LaunchRoute, deployment_params
from models import LiteLLMParamsBody, ModelInfoBody
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

FIND_THE_TOOL: Final = "Find the inventory tool and call it for Linz."
RECALL: Final = "Thanks. Now tell me only the number of units the inventory tool reported for Linz."
CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.TOOL_SEARCH, Capability.REASONING)
OTHER_TOOLS: Final = (
    "get_weather",
    "convert_currency",
    "get_stock_price",
    "send_email",
    "create_calendar_event",
    "list_calendar_events",
    "translate_text",
    "get_exchange_rate",
    "book_flight",
    "cancel_flight",
    "get_flight_status",
    "book_hotel",
    "cancel_hotel",
    "get_news_headlines",
    "search_recipes",
    "get_movie_showtimes",
    "order_food",
    "track_package",
    "get_traffic_report",
    "get_air_quality",
    "get_sports_scores",
    "create_todo",
    "list_todos",
    "delete_todo",
    "get_horoscope",
    "get_time_zone",
    "calculate_mortgage",
    "get_crypto_price",
    "play_music",
    "set_alarm",
    "get_bus_schedule",
    "find_parking",
    "get_gas_prices",
    "reserve_table",
    "get_pharmacy_hours",
    "check_library_book",
    "get_tide_times",
    "get_ski_report",
    "rent_bike",
)
CLAUDE_SEARCH: Final[JsonObject] = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
INVOKE_SEARCH_REPLAY_BUG: Final = KnownBug(
    reason=(
        "when Claude thinks after its tool search, the Bedrock Invoke chat replay puts the thinking block first, so "
        "Claude answers 400 for a thinking block bound to a different conversation"
    ),
    error=openai.BadRequestError,
    says="bound to a different conversation",
)
CLAUDE_CODE_TOOL_SEARCH: Final = "ToolSearch"


def _deferred(*, with_inventory: bool) -> tuple[tuple[str, str], ...]:
    inventory: Final = ((TOOL_NAME, "Look up the units in stock for one warehouse."),) if with_inventory else ()
    return (*inventory, *((name, f"{name.replace('_', ' ').capitalize()} for the user.") for name in OTHER_TOOLS))


def _chat_tools(*, with_inventory: bool) -> tuple[JsonObject, ...]:
    return (
        CLAUDE_SEARCH,
        *(
            {
                "type": "function",
                "defer_loading": True,
                "function": {"name": name, "description": description, "parameters": TOOL_SCHEMA},
            }
            for name, description in _deferred(with_inventory=with_inventory)
        ),
    )


def _responses_tools(*, with_inventory: bool) -> tuple[JsonObject, ...]:
    return (
        {"type": "tool_search"},
        *(
            {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": TOOL_SCHEMA,
                "strict": False,
                "defer_loading": True,
            }
            for name, description in _deferred(with_inventory=with_inventory)
        ),
    )


def _claude_code_tools() -> tuple[JsonObject, ...]:
    return (
        {
            "name": CLAUDE_CODE_TOOL_SEARCH,
            "description": "Search for deferred tools by keyword and load them.",
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
        *(
            {"name": name, "description": description, "input_schema": TOOL_SCHEMA, "defer_loading": True}
            for name, description in _deferred(with_inventory=True)
        ),
    )


def _chat_searched(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    if index != 0:
        return
    searched: Final = any(provider_fields(reply).get("server_tool_calls") for reply in replies)
    called: Final = any(
        call.function.name == TOOL_NAME
        for reply in replies
        for call in reply.choices[0].message.tool_calls or ()
        if call.type == "function"
    )
    if not (searched and called):
        raise ShapeNotProduced(f"turn 1 searched: {searched}, called {TOOL_NAME}: {called}")


def _responses_searched(index: int, replies: tuple[Response, ...]) -> None:
    if index != 0:
        return
    types: Final = tuple(item.type for reply in replies for item in reply.output)
    if "tool_search_call" not in types or "function_call" not in types:
        raise ShapeNotProduced(f"turn 1 output items: {types}")


def _messages_searched(index: int, replies: tuple[BetaMessage, ...]) -> None:
    if index != 0:
        return
    names: Final = tuple(block.name for reply in replies for block in reply.content if block.type == "tool_use")
    if CLAUDE_CODE_TOOL_SEARCH not in names or TOOL_NAME not in names:
        raise ShapeNotProduced(f"turn 1 tool calls: {names}")


def _tool_search_answer(units: int) -> Callable[[BetaToolUseBlock], JsonObject]:
    def answer(call: BetaToolUseBlock) -> JsonObject:
        if call.name == CLAUDE_CODE_TOOL_SEARCH:
            return {
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": [{"type": "tool_reference", "tool_name": TOOL_NAME}],
            }
        return {"type": "tool_result", "tool_use_id": call.id, "content": inventory_output(units)}

    return answer


def _bedrock_invoke(model: str, provider_route: LaunchRoute) -> LiteLLMParamsBody:
    converse: Final = deployment_params(model, provider_route)
    return converse.model_copy(update={"model": converse.model.replace("bedrock/", "bedrock/invoke/", 1)})


class TestToolSearchWithDeferredTools:
    @launch_legs(
        Route.CHAT_COMPLETIONS,
        Mode.NONSTREAM,
        frozenset({"bedrock"}),
        CAPABILITIES,
        bugs={"bedrock": INVOKE_SEARCH_REPLAY_BUG.on_some_runs()},
    )
    def test_chat_on_bedrock_invoke_drops_the_search_result_for_a_tool_it_no_longer_sends(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        name: Final = register(proxy, resources, _bedrock_invoke(model, provider_route))
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = (
                Turn(FIND_THE_TOOL, _chat_tools(with_inventory=True)),
                Turn(RECALL, _chat_tools(with_inventory=False)),
            )
            last: Final = hold_chat(
                client,
                name,
                turns,
                stream=False,
                answer=chat_inventory_answer(units),
                checkpoint=_chat_searched,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    @launch_legs(Route.RESPONSES, Mode.NONSTREAM, frozenset({"vertex_ai"}), CAPABILITIES, among=CLAUDE_MODELS)
    def test_responses_on_claude_replays_the_search_from_the_resent_history(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = (
                Turn(FIND_THE_TOOL, _responses_tools(with_inventory=True)),
                Turn(RECALL, _responses_tools(with_inventory=False)),
            )
            last: Final = hold_responses(
                client,
                name,
                turns,
                stream=False,
                answer=responses_inventory_answer(units),
                checkpoint=_responses_searched,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    @launch_legs(Route.RESPONSES, Mode.STREAM, frozenset({"openai"}), CAPABILITIES)
    def test_streamed_responses_on_openai(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = (
                Turn(FIND_THE_TOOL, _responses_tools(with_inventory=True)),
                Turn(RECALL, _responses_tools(with_inventory=True)),
            )
            last: Final = hold_responses(
                client,
                name,
                turns,
                stream=True,
                answer=responses_inventory_answer(units),
                checkpoint=_responses_searched,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    @launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"openai"}), CAPABILITIES)
    def test_streamed_messages_on_openai_replays_claude_codes_tool_search_as_a_native_search(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        name: Final = register(
            proxy, resources, deployment_params(model, provider_route), ModelInfoBody(deferred_tools="native")
        )
        client: Final = sdk.anthropic(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = (Turn(FIND_THE_TOOL, _claude_code_tools()), Turn(RECALL, _claude_code_tools()))
            last: Final = hold_messages(
                client,
                name,
                turns,
                stream=True,
                answer=_tool_search_answer(units),
                checkpoint=_messages_searched,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)
