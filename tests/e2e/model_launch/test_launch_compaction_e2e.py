"""Live e2e: a launch model compacts the conversation on the third turn and still knows the first turn's tool result
on the fourth, which it can only learn from the summary.

The third turn carries a long transport report that pushes the history past the provider's lowest compaction trigger,
50,000 input tokens on Claude. LiteLLM keeps Claude's compaction block in `provider_specific_fields` on chat, turns it
into a `compaction` output item on /v1/responses, sends the block back first on replay, and adds the compaction beta on
Bedrock and Azure when the history holds one."""

from __future__ import annotations

from typing import Final

import pytest
from anthropic.types.beta import BetaMessage
from e2e_metadata import Capability, Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import USER_TURNS
from model_launch.hosted_conversations import (
    CHAT_INVENTORY_TOOL,
    CLAUDE_MODELS,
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
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.REASONING)
TRIGGER_TOKENS: Final = 50_000
COMPACTING_TURN: Final = 2
COMPACTION: Final[JsonObject] = {"context_management": [{"type": "compaction", "compact_threshold": TRIGGER_TOKENS}]}
COMPACT_EDIT: Final[JsonObject] = {
    "type": "compact_20260112",
    "trigger": {"type": "input_tokens", "value": TRIGGER_TOKENS},
}
COMPACT_BETA: Final = "compact-2026-01-12"
CLAUDE_VERTEX: Final = frozenset[LaunchRoute]({"vertex_ai"})
CONTEXT_MANAGEMENT_BETA: Final = "context-management-2025-06-27"
TRANSPORT_REPORT: Final = "\n".join(
    f"Transport report line {n}: the road section {n} between Linz and Graz has a {n % 7 + 1} percent grade, a toll "
    f"of {n % 13 + 2} euro and {n % 5} rail sidings."
    for n in range(1800)
)
CHAT_STREAM_COMPACTION_BUG: Final = KnownBug(
    reason=(
        "LiteLLM streams the compaction block as a list entry with no index, so the OpenAI SDK's stream helper "
        "raises before the turn ends"
    ),
    error=RuntimeError,
    says="Expected list delta entry to have an `index` key",
)
OPENAI_MESSAGES_COMPACTION_BUG: Final = KnownBug(
    reason="the /v1/messages to Responses adapter drops OpenAI's compaction item, so no compaction block comes back",
    error=ShapeNotProduced,
    says="no compaction",
)


def _turns(tools: tuple[JsonObject, ...], extra_body: JsonObject) -> tuple[Turn, ...]:
    return (
        Turn(USER_TURNS[0], tools, extra_body),
        Turn(USER_TURNS[1], tools, extra_body),
        Turn(
            f"Here is the transport report for the region.\n\n{TRANSPORT_REPORT}\n\n{USER_TURNS[2]}", tools, extra_body
        ),
        Turn(USER_TURNS[3], tools, extra_body),
    )


def _compacted(index: int, found: bool, seen: str) -> None:
    if index == COMPACTING_TURN and not found:
        raise ShapeNotProduced(f"no compaction on turn {COMPACTING_TURN + 1}: {seen}")


def _chat_compacted(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    fields: Final = tuple(provider_fields(reply) for reply in replies)
    _compacted(index, any(field.get("compaction_blocks") for field in fields), repr(tuple(sorted(f) for f in fields)))


def _responses_compacted(index: int, replies: tuple[Response, ...]) -> None:
    types: Final = tuple(item.type for reply in replies for item in reply.output)
    _compacted(index, "compaction" in types, repr(types))


def _messages_compacted(index: int, replies: tuple[BetaMessage, ...]) -> None:
    types: Final = tuple(block.type for reply in replies for block in reply.content)
    _compacted(index, "compaction" in types, repr(types))


class TestCompactionMidConversation:
    @launch_legs(Route.CHAT_COMPLETIONS, Mode.NONSTREAM, CLAUDE_VERTEX, CAPABILITIES, among=CLAUDE_MODELS)
    def test_chat_conversation_that_compacts(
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
        CLAUDE_VERTEX,
        CAPABILITIES,
        bugs=dict.fromkeys(("claude-opus-5-6-vertex_ai", "claude-sonnet-5-6-vertex_ai"), CHAT_STREAM_COMPACTION_BUG),
        among=CLAUDE_MODELS,
    )
    def test_streamed_chat_conversation_that_compacts(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_chat(proxy, resources, sdk, model, provider_route, bug, stream=True)

    @launch_legs(Route.RESPONSES, Mode.NONSTREAM, CLAUDE_VERTEX, CAPABILITIES, among=CLAUDE_MODELS)
    def test_responses_conversation_that_compacts(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_responses(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(Route.RESPONSES, Mode.STREAM, CLAUDE_VERTEX, CAPABILITIES, among=CLAUDE_MODELS)
    def test_streamed_responses_conversation_that_compacts(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_responses(proxy, resources, sdk, model, provider_route, bug, stream=True)

    @launch_legs(Route.MESSAGES, Mode.NONSTREAM, frozenset({"azure_ai"}), CAPABILITIES)
    def test_messages_conversation_that_compacts(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        edits: Final[JsonObject] = {"context_management": {"edits": [COMPACT_EDIT]}}
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, edits, (COMPACT_BETA,), stream=False)

    @launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"bedrock"}), CAPABILITIES)
    def test_streamed_messages_conversation_that_clears_thinking_and_compacts(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        clear_thinking: Final[JsonObject] = {
            "type": "clear_thinking_20251015",
            "keep": {"type": "thinking_turns", "value": 1},
        }
        edits: Final[JsonObject] = {"context_management": {"edits": [clear_thinking, COMPACT_EDIT]}}
        betas: Final = (COMPACT_BETA, CONTEXT_MANAGEMENT_BETA)
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, edits, betas, stream=True)

    @launch_legs(
        Route.MESSAGES,
        Mode.NONSTREAM,
        frozenset({"openai"}),
        CAPABILITIES,
        bugs={
            "gpt-6.2-sol-openai": OPENAI_MESSAGES_COMPACTION_BUG,
            "gpt-6.3-astra-openai": OPENAI_MESSAGES_COMPACTION_BUG,
        },
    )
    def test_messages_conversation_on_openai_that_compacts(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        edits: Final[JsonObject] = {"context_management": {"edits": [COMPACT_EDIT]}}
        self._hold_messages(proxy, resources, sdk, model, provider_route, bug, edits, (COMPACT_BETA,), stream=False)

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
                _turns((CHAT_INVENTORY_TOOL,), COMPACTION),
                stream=stream,
                answer=chat_inventory_answer(units),
                checkpoint=_chat_compacted,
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
                _turns((RESPONSES_INVENTORY_TOOL,), COMPACTION),
                stream=stream,
                answer=responses_inventory_answer(units),
                checkpoint=_responses_compacted,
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
        edits: JsonObject,
        betas: tuple[str, ...],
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
                _turns((MESSAGES_INVENTORY_TOOL,), edits),
                stream=stream,
                answer=messages_inventory_answer(units),
                checkpoint=_messages_compacted,
                betas=betas,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)
