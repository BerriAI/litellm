"""Live e2e: a launch model that supports OpenAI's persistent reasoning holds the suite's tool conversation with it
switched on, then answers a last turn sent without it.

LiteLLM keeps the persistent reasoning items OpenAI writes in `provider_specific_fields` on chat, carries them inside a
redacted thinking block on /v1/messages (its own carrier block when no reasoning item follows them), and drops them
from the replay once a turn no longer asks for persistent reasoning. The case runs only on models whose cost map row
supports it and on gateways from v1.117.0, the first release that sends it."""

from __future__ import annotations

import base64
import re
from typing import Final, cast

import pytest
from anthropic.types.beta import BetaMessage
from e2e_metadata import Capability, Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import USER_TURNS
from model_launch.hosted_conversations import (
    CHAT_INVENTORY_TOOL,
    MESSAGES_INVENTORY_TOOL,
    RESPONSES_INVENTORY_TOOL,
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
from openai import omit
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from openai.types.shared_params import Reasoning
from proxy_client import ProxyClient
from pydantic import BaseModel, ConfigDict, TypeAdapter

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.REASONING)
FIRST_RELEASE: Final = (1, 117)
PERSISTENT: Final[JsonObject] = {"experimental": {"persistent": {"deadline": "24h"}}}
PERSISTENT_EFFORT: Final[JsonObject] = {"reasoning_effort": PERSISTENT}
PERSISTENT_ITEMS: Final = frozenset({"reasoning_deadline", "current_time_reminder"})
CALL_AND_SAY: Final = "Call get_inventory for Linz, then say the units."
TURN_SETTINGS: Final = "litellm_encrypted_reasoning:litellm_turn_settings:"
CLOCK: Final[JsonObject] = {"type": "clock"}


def _skip_without_persistent_reasoning(proxy: ProxyClient, model: str) -> None:
    version: Final = re.match(r"(\d+)\.(\d+)", proxy.litellm_version() or "")
    if version is None or (int(version[1]), int(version[2])) < FIRST_RELEASE:
        pytest.skip(
            f"the gateway runs {proxy.litellm_version()}, older than the first release with persistent reasoning"
        )
    row: Final = proxy.model_cost_map().get(model)
    if row is None or not row.supports_persistent_reasoning:
        pytest.skip(f"the cost map does not list persistent reasoning for {model}")


class PersistentItem(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    type: str


class TurnSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    persistent_reasoning_items: tuple[PersistentItem, ...] = ()


PERSISTENT_ITEM_LIST: Final = TypeAdapter(tuple[PersistentItem, ...])


def _carried_items(data: str) -> frozenset[str]:
    if not data.startswith(TURN_SETTINGS):
        return frozenset()
    encoded: Final = data.removeprefix(TURN_SETTINGS).split(";", 1)[0]
    settings: Final = TurnSettings.model_validate_json(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    return frozenset(item.type for item in settings.persistent_reasoning_items)


def _first_turn(index: int, seen: frozenset[str]) -> None:
    if index == 0 and not seen & PERSISTENT_ITEMS:
        raise ShapeNotProduced(f"turn 1 carried no persistent reasoning items: {sorted(seen)}")


def _chat_persistent(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    items: Final = tuple(
        PERSISTENT_ITEM_LIST.validate_python(provider_fields(reply).get("persistent_reasoning_items") or ())
        for reply in replies
    )
    _first_turn(index, frozenset(item.type for listed in items for item in listed))


def _responses_persistent(index: int, replies: tuple[Response, ...]) -> None:
    _first_turn(index, frozenset(item.type for reply in replies for item in reply.output))


def _messages_persistent(index: int, replies: tuple[BetaMessage, ...]) -> None:
    carried: Final = frozenset(
        item
        for reply in replies
        for block in reply.content
        if block.type == "redacted_thinking"
        for item in _carried_items(block.data)
    )
    _first_turn(index, carried)


class TestPersistentReasoning:
    @launch_legs(Route.CHAT_COMPLETIONS, Mode.NONSTREAM, frozenset({"openai"}), CAPABILITIES)
    def test_chat_conversation_that_turns_persistent_reasoning_off_for_its_last_turn(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        _skip_without_persistent_reasoning(proxy, model)
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())
        tools: Final = (CHAT_INVENTORY_TOOL,)

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = (
                Turn(USER_TURNS[0], tools, PERSISTENT_EFFORT),
                Turn(USER_TURNS[1], tools, PERSISTENT_EFFORT),
                Turn(USER_TURNS[2], tools, PERSISTENT_EFFORT),
                Turn(USER_TURNS[3], tools),
            )
            last: Final = hold_chat(
                client,
                name,
                turns,
                stream=False,
                answer=chat_inventory_answer(units),
                checkpoint=_chat_persistent,
                reasoning_effort=omit,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    @launch_legs(Route.RESPONSES, Mode.NONSTREAM, frozenset({"openai"}), CAPABILITIES)
    def test_responses_conversation_with_persistent_reasoning(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        _skip_without_persistent_reasoning(proxy, model)
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())
        tools: Final = (RESPONSES_INVENTORY_TOOL, CLOCK)
        reasoning: Final = cast(Reasoning, {"summary": "auto", **PERSISTENT})

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = tuple(Turn(prompt, tools) for prompt in USER_TURNS)
            last: Final = hold_responses(
                client,
                name,
                turns,
                stream=False,
                answer=responses_inventory_answer(units),
                checkpoint=_responses_persistent,
                reasoning=reasoning,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    @launch_legs(Route.MESSAGES, Mode.NONSTREAM, frozenset({"openai"}), CAPABILITIES)
    def test_messages_conversation_that_turns_persistent_reasoning_off_for_its_last_turn(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"openai"}), CAPABILITIES)
    def test_streamed_messages_conversation_that_turns_persistent_reasoning_off_for_its_last_turn(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, stream=True)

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
        _skip_without_persistent_reasoning(proxy, model)
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.anthropic(resources.key())
        tools: Final = (MESSAGES_INVENTORY_TOOL,)

        def hold() -> Recall:
            units: Final = fresh_units()
            turns: Final = (
                Turn(CALL_AND_SAY, tools, PERSISTENT_EFFORT),
                Turn(USER_TURNS[1], tools, PERSISTENT_EFFORT),
                Turn(USER_TURNS[2], tools, PERSISTENT_EFFORT),
                Turn(USER_TURNS[3], tools),
            )
            last: Final = hold_messages(
                client,
                name,
                turns,
                stream=stream,
                answer=messages_inventory_answer(units),
                checkpoint=_messages_persistent,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)
