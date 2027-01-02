"""Live e2e: a launch model cites a short stock table in its answer, calls get_inventory on the next turn, and still
knows the table's count on the turn after, with every cited turn resent.

LiteLLM joins Claude's text blocks into one message, keeps each block's citations in `provider_specific_fields` (one
citation per stream chunk), and on Bedrock keeps Converse's search result citations in `citationsContent`, also as
`url_citation` annotations from v1.116.0. On /v1/responses the table goes in as a text `input_file`, the shape a
Responses client sends a file in."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Final

import openai
import pytest
from anthropic.types.beta import BetaMessage
from e2e_metadata import Capability, Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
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
    inventory_output,
    launch_legs,
    messages_inventory_answer,
    provider_fields,
    register_launch,
    responses_inventory_answer,
)
from model_launch.launch_models import LaunchRoute
from openai.types.chat import ChatCompletion, ChatCompletionMessageFunctionToolCall
from openai.types.responses import Response
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.REASONING)
CITE: Final = (
    "Think about the table, write one sentence, think again, then answer with the Linz units and cite the line."
)
CALL_THE_TOOL: Final = "Now call get_inventory for Graz and then tell me its units in one sentence."
RECALL: Final = "Thanks. Now tell me only the number of units the stock table document lists for Linz."
STOCK_TABLE_TOOL: Final = "get_stock_table"
STOCK_TABLE_URL: Final = "https://example.com/stock-table"
CLAUDE_VERTEX: Final = frozenset[LaunchRoute]({"vertex_ai"})
BEDROCK_TEXT_DOCUMENT_BUG: Final = KnownBug(
    reason=(
        "Bedrock Converse answers 500 for a text document source instead of sending it as text, and the base64 form "
        "drops its citations switch"
    ),
    error=openai.InternalServerError,
    says="only supports base64-encoded document sources",
)
RESPONSES_TEXT_FILE_BUG: Final = KnownBug(
    reason=(
        "Claude routes answer 400 for a text/plain input_file, since LiteLLM sends every file as base64, which "
        "Anthropic takes only for PDFs"
    ),
    error=openai.BadRequestError,
    says="document.source.base64.media_type",
)


def _stock_table(linz: int) -> str:
    return f"Warehouse stock table, counted on 2026-12-01.\nWels: 58 units\nLinz: {linz} units\nSteyr: 31 units\nKrems: 74 units\n"


def _document(linz: int) -> JsonObject:
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": _stock_table(linz)},
        "title": "Stock table",
        "citations": {"enabled": True},
    }


def _chat_cited(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    if index != 0:
        return
    fields: Final = tuple(provider_fields(reply) for reply in replies)
    if not any(field.get("citations") or field.get("citation") for field in fields):
        raise ShapeNotProduced(f"turn 1 carried no citation: {fields!r}")


def _responses_cited(index: int, replies: tuple[Response, ...]) -> None:
    if index != 0:
        return
    annotations: Final = tuple(
        annotation
        for reply in replies
        for item in reply.output
        if item.type == "message"
        for part in item.content
        if part.type == "output_text"
        for annotation in part.annotations
    )
    if not annotations:
        raise ShapeNotProduced("turn 1 carried no output_text annotation for the stock table")


def _bedrock_cited(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    if index != 0:
        return
    annotated: Final = any(reply.choices[0].message.annotations for reply in replies)
    cited: Final = any(provider_fields(reply).get("citationsContent") for reply in replies)
    if not (annotated or cited):
        raise ShapeNotProduced("turn 1 carried no url_citation annotation or citationsContent for the stock table")


def _messages_cited(index: int, replies: tuple[BetaMessage, ...]) -> None:
    if index != 0:
        return
    cited: Final = any(block.type == "text" and block.citations for reply in replies for block in reply.content)
    if not cited:
        raise ShapeNotProduced("turn 1 had no text block with citations")


def _search_result_answer(linz: int, units: int) -> Callable[[ChatCompletionMessageFunctionToolCall], JsonObject]:
    def answer(call: ChatCompletionMessageFunctionToolCall) -> JsonObject:
        if call.function.name != STOCK_TABLE_TOOL:
            return {"role": "tool", "tool_call_id": call.id, "content": inventory_output(units)}
        table: Final = _stock_table(linz)
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "content": table,
            "search_results": [
                {
                    "source": STOCK_TABLE_URL,
                    "title": "Stock table",
                    "content": [{"type": "text", "text": line} for line in table.strip().split("\n")],
                    "citations": {"enabled": True},
                }
            ],
        }

    return answer


class TestDocumentCitations:
    @launch_legs(Route.CHAT_COMPLETIONS, Mode.NONSTREAM, CLAUDE_VERTEX, CAPABILITIES, among=CLAUDE_MODELS)
    def test_chat_conversation_that_cites_a_document(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_chat_on_document(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(Route.CHAT_COMPLETIONS, Mode.STREAM, CLAUDE_VERTEX, CAPABILITIES, among=CLAUDE_MODELS)
    def test_streamed_chat_conversation_that_cites_a_document(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_chat_on_document(proxy, resources, sdk, model, provider_route, bug, stream=True)

    @launch_legs(
        Route.CHAT_COMPLETIONS,
        Mode.NONSTREAM,
        frozenset({"bedrock"}),
        CAPABILITIES,
        bugs={"bedrock": BEDROCK_TEXT_DOCUMENT_BUG},
    )
    def test_chat_conversation_on_bedrock_that_cites_a_document(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        self._hold_chat_on_document(proxy, resources, sdk, model, provider_route, bug, stream=False)

    @launch_legs(Route.CHAT_COMPLETIONS, Mode.NONSTREAM, frozenset({"bedrock"}), CAPABILITIES)
    def test_chat_conversation_on_bedrock_that_cites_a_tool_search_result(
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
        stock_table_tool: Final[JsonObject] = {
            "type": "function",
            "function": {
                "name": STOCK_TABLE_TOOL,
                "description": "Return the warehouse stock table document.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        tools: Final = (CHAT_INVENTORY_TOOL, stock_table_tool)

        def hold() -> Recall:
            linz: Final = fresh_units()
            turns: Final = (
                Turn(f"Call {STOCK_TABLE_TOOL} to read the stock table. {CITE}", tools),
                Turn(CALL_THE_TOOL, tools),
                Turn(RECALL, tools),
            )
            last: Final = hold_chat(
                client,
                name,
                turns,
                stream=False,
                answer=_search_result_answer(linz, fresh_units()),
                checkpoint=_bedrock_cited,
            )
            return Recall(last, str(linz))

        assert_case_holds(hold, bug)

    @launch_legs(
        Route.RESPONSES,
        Mode.NONSTREAM,
        CLAUDE_VERTEX,
        CAPABILITIES,
        bugs={"vertex_ai": RESPONSES_TEXT_FILE_BUG},
        among=CLAUDE_MODELS,
    )
    def test_responses_conversation_that_cites_a_text_file(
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
        tools: Final = (RESPONSES_INVENTORY_TOOL,)

        def hold() -> Recall:
            linz: Final = fresh_units()
            text_file: Final[JsonObject] = {
                "type": "input_file",
                "filename": "stock_table.txt",
                "file_data": f"data:text/plain;base64,{base64.b64encode(_stock_table(linz).encode()).decode()}",
            }
            turns: Final = (
                Turn((text_file, {"type": "input_text", "text": CITE}), tools),
                Turn(CALL_THE_TOOL, tools),
                Turn(RECALL, tools),
            )
            last: Final = hold_responses(
                client,
                name,
                turns,
                stream=False,
                answer=responses_inventory_answer(fresh_units()),
                checkpoint=_responses_cited,
            )
            return Recall(last, str(linz))

        assert_case_holds(hold, bug)

    @launch_legs(Route.MESSAGES, Mode.STREAM, CLAUDE_VERTEX, CAPABILITIES, among=CLAUDE_MODELS)
    def test_streamed_messages_conversation_that_cites_a_document(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.anthropic(resources.key())
        tools: Final = (MESSAGES_INVENTORY_TOOL,)

        def hold() -> Recall:
            linz: Final = fresh_units()
            turns: Final = (
                Turn((_document(linz), {"type": "text", "text": CITE}), tools),
                Turn(CALL_THE_TOOL, tools),
                Turn(RECALL, tools),
            )
            last: Final = hold_messages(
                client,
                name,
                turns,
                stream=True,
                answer=messages_inventory_answer(fresh_units()),
                checkpoint=_messages_cited,
            )
            return Recall(last, str(linz))

        assert_case_holds(hold, bug)

    def _hold_chat_on_document(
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
        tools: Final = (CHAT_INVENTORY_TOOL,)

        def hold() -> Recall:
            linz: Final = fresh_units()
            turns: Final = (
                Turn((_document(linz), {"type": "text", "text": CITE}), tools),
                Turn(CALL_THE_TOOL, tools),
                Turn(RECALL, tools),
            )
            last: Final = hold_chat(
                client,
                name,
                turns,
                stream=stream,
                answer=chat_inventory_answer(fresh_units()),
                checkpoint=_chat_cited,
            )
            return Recall(last, str(linz))

        assert_case_holds(hold, bug)
