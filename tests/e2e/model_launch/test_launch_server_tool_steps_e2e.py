"""Live e2e: a launch model runs server-side tool steps (code execution and a remote MCP tool) and calls get_inventory
in the same turn, then holds three more turns with that turn resent and still knows the get_inventory result.

LiteLLM keeps Claude's server tool calls and results in `provider_specific_fields` on chat and as output items on
/v1/responses, puts them back in Claude's order on replay, and pairs OpenAI's MCP calls with their results on
/v1/messages. The MCP tool is DeepWiki's public server, which needs no credentials. Code execution runs through OpenAI's
code interpreter on /v1/responses, and through Anthropic's code execution tool on /v1/messages to OpenAI."""

from __future__ import annotations

from typing import Final

import openai
import pytest
from anthropic.types.beta import BetaMessage
from e2e_metadata import Capability, Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import TOOL_NAME, USER_TURNS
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

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.REASONING)
MCP_SERVER_URL: Final = "https://mcp.deepwiki.com/mcp"
MCP_SERVER: Final = "deepwiki"
MCP_TOOL: Final = "read_wiki_structure"
MCP_BETA: Final = "mcp-client-2025-11-20"
MCP: Final[JsonObject] = {
    "type": "mcp",
    "server_label": MCP_SERVER,
    "server_url": MCP_SERVER_URL,
    "require_approval": "never",
    "allowed_tools": [MCP_TOOL],
}
CLAUDE_CODE_EXECUTION: Final[JsonObject] = {"type": "code_execution_20250825", "name": "code_execution"}
CODE_INTERPRETER: Final[JsonObject] = {"type": "code_interpreter", "container": {"type": "auto"}}
MESSAGES_MCP_TOOLSET: Final[JsonObject] = {
    "type": "mcp_toolset",
    "mcp_server_name": MCP_SERVER,
    "default_config": {"enabled": False},
    "configs": {MCP_TOOL: {"enabled": True}},
}
MESSAGES_MCP_SERVERS: Final[JsonObject] = {"mcp_servers": [{"type": "url", "url": MCP_SERVER_URL, "name": MCP_SERVER}]}
WIKI_STEP: Final = f"use the {MCP_SERVER} {MCP_TOOL} tool on the repo openai/openai-python"
CODE_AND_WIKI: Final = (
    f"Use the code tool to compute 17 times 23. Then {WIKI_STEP}. Then call get_inventory for Linz. Then answer with "
    "the product, the units and the title of the first wiki section."
)
WIKI_ONLY: Final = f"First {WIKI_STEP}. Then call get_inventory for Linz. Then answer with the units and the title of the first wiki section."
CODE_ONLY: Final = "Use the code tool to compute 17 times 23. Then call get_inventory for Linz. Then answer with the product and the units."
PRODUCT: Final = "391"
WHICH_SECTION: Final = "What was the title of the first wiki section? Answer with the title only."
WHICH_PRODUCT: Final = "What did the code tool compute? Answer with the number only."
CLAUDE_MCP_ROUTES: Final = frozenset[LaunchRoute]({"azure_ai"})
OPENAI_ROUTES: Final = frozenset[LaunchRoute]({"openai"})
MCP_CHAT_REPLAY_BUG: Final = KnownBug(
    reason=(
        "chat completions drop Claude's MCP connector call from the resent turn, so Claude answers 400 for a thinking "
        "block bound to a different conversation (open fix #55244)"
    ),
    error=openai.BadRequestError,
    says="bound to a different conversation",
)
OPENAI_MESSAGES_CODE_BUG: Final = KnownBug(
    reason=(
        "/v1/messages to OpenAI sends Anthropic's code execution tool to the model as a function the client has to run, "
        "so no server code step comes back (open fix #61620)"
    ),
    error=ShapeNotProduced,
    says="short of a server code step",
)
MCP_RESPONSES_BUG: Final = KnownBug(
    reason="/v1/responses drops Claude's MCP connector call and its result, so no mcp_call item comes back (open fix #55244)",
    error=ShapeNotProduced,
    says="'mcp_call']",
)


def _turns(
    first: str, tools: tuple[JsonObject, ...], extra_body: JsonObject | None = None, second: str = WHICH_SECTION
) -> tuple[Turn, ...]:
    return tuple(Turn(prompt, tools, extra_body or {}) for prompt in (first, second, USER_TURNS[2], USER_TURNS[3]))


def _first_turn(index: int, steps: frozenset[str], needed: frozenset[str]) -> None:
    if index == 0 and not needed <= steps:
        raise ShapeNotProduced(f"turn 1 ran {sorted(steps)}, short of {sorted(needed - steps)}")


def _chat_steps(index: int, replies: tuple[ChatCompletion, ...]) -> None:
    fields: Final = tuple(provider_fields(reply) for reply in replies)
    calls: Final = frozenset(
        call.function.name
        for reply in replies
        for call in reply.choices[0].message.tool_calls or ()
        if call.type == "function"
    )
    steps: Final = frozenset(key for field in fields for key in field if field.get(key)) | calls
    _first_turn(index, steps, frozenset({"tool_results", TOOL_NAME}))


def _responses_steps(code: bool) -> Checkpoint[Response]:
    needed: Final = frozenset({"mcp_call", "function_call", *(("code_interpreter_call",) if code else ())})

    def check(index: int, replies: tuple[Response, ...]) -> None:
        items: Final = tuple(item for reply in replies for item in reply.output)
        failed: Final = tuple(item for item in items if item.type == "mcp_call" and item.error)
        if index == 0 and failed:
            raise ShapeNotProduced(f"the MCP server answered with an error: {failed[0].error}")
        _first_turn(index, frozenset(item.type for item in items), needed)
        if index == 0 and code and PRODUCT not in replies[-1].output_text:
            raise ShapeNotProduced(f"turn 1 never gave the product {PRODUCT}: {replies[-1].output_text!r}")

    return check


def _messages_steps(index: int, replies: tuple[BetaMessage, ...]) -> None:
    blocks: Final = tuple(block for reply in replies for block in reply.content)
    if index == 0 and any(block.type == "mcp_tool_result" and block.is_error for block in blocks):
        raise ShapeNotProduced("the MCP server answered with an error")
    names: Final = frozenset(block.name for block in blocks if block.type == "tool_use")
    _first_turn(index, frozenset(block.type for block in blocks) | names, frozenset({"mcp_tool_use", TOOL_NAME}))


def _messages_code_step(index: int, replies: tuple[BetaMessage, ...]) -> None:
    blocks: Final = tuple(block for reply in replies for block in reply.content)
    ran_code: Final = any(
        block.type == "server_tool_use" or block.type.endswith("code_execution_tool_result") for block in blocks
    )
    called: Final = any(block.type == "tool_use" and block.name == TOOL_NAME for block in blocks)
    if index == 0 and not (ran_code and called):
        raise ShapeNotProduced(f"turn 1 ran {sorted(block.type for block in blocks)}, short of a server code step")


class TestServerSideToolSteps:
    @launch_legs(
        Route.CHAT_COMPLETIONS,
        Mode.NONSTREAM,
        CLAUDE_MCP_ROUTES,
        CAPABILITIES,
        bugs={
            "azure_ai": MCP_CHAT_REPLAY_BUG.on_some_runs(),
            "claude-sonnet-5-6-azure_ai": MCP_CHAT_REPLAY_BUG,
            "claude-opus-5-6-azure_ai": None,
        },
    )
    def test_chat_conversation_with_an_mcp_tool(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        tools: Final = (MCP, CHAT_INVENTORY_TOOL)
        self._hold_chat(proxy, resources, sdk, model, provider_route, bug, _turns(WIKI_ONLY, tools))

    @launch_legs(
        Route.RESPONSES,
        Mode.NONSTREAM,
        CLAUDE_MCP_ROUTES,
        CAPABILITIES,
        bugs={"azure_ai": MCP_RESPONSES_BUG},
    )
    def test_responses_conversation_with_an_mcp_tool(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        tools: Final = (MCP, RESPONSES_INVENTORY_TOOL)
        self._hold_responses(
            proxy, resources, sdk, model, provider_route, bug, _turns(WIKI_ONLY, tools), stream=False, code=False
        )

    @launch_legs(Route.RESPONSES, Mode.STREAM, OPENAI_ROUTES, CAPABILITIES)
    def test_streamed_responses_conversation_with_the_code_interpreter_and_an_mcp_tool(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
    ) -> None:
        tools: Final = (CODE_INTERPRETER, MCP, RESPONSES_INVENTORY_TOOL)
        self._hold_responses(
            proxy, resources, sdk, model, provider_route, bug, _turns(CODE_AND_WIKI, tools), stream=True, code=True
        )

    @launch_legs(Route.MESSAGES, Mode.STREAM, OPENAI_ROUTES, CAPABILITIES)
    def test_streamed_messages_conversation_with_an_mcp_tool(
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
        tools: Final = (MESSAGES_MCP_TOOLSET, MESSAGES_INVENTORY_TOOL)

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_messages(
                client,
                name,
                _turns(WIKI_ONLY, tools, MESSAGES_MCP_SERVERS),
                stream=True,
                answer=messages_inventory_answer(units),
                checkpoint=_messages_steps,
                betas=(MCP_BETA,),
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    @launch_legs(Route.MESSAGES, Mode.STREAM, OPENAI_ROUTES, CAPABILITIES, bugs={"openai": OPENAI_MESSAGES_CODE_BUG})
    def test_streamed_messages_conversation_with_code_execution(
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
        tools: Final = (CLAUDE_CODE_EXECUTION, MESSAGES_INVENTORY_TOOL)

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_messages(
                client,
                name,
                _turns(CODE_ONLY, tools, second=WHICH_PRODUCT),
                stream=True,
                answer=messages_inventory_answer(units),
                checkpoint=_messages_code_step,
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)

    def _hold_chat(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        model: str,
        provider_route: LaunchRoute,
        bug: KnownBug | None,
        turns: tuple[Turn, ...],
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_chat(
                client,
                name,
                turns,
                stream=False,
                answer=chat_inventory_answer(units),
                checkpoint=_chat_steps,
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
        turns: tuple[Turn, ...],
        *,
        stream: bool,
        code: bool,
    ) -> None:
        name: Final = register_launch(proxy, resources, model, provider_route)
        client: Final = sdk.openai(resources.key())

        def hold() -> Recall:
            units: Final = fresh_units()
            last: Final = hold_responses(
                client,
                name,
                turns,
                stream=stream,
                answer=responses_inventory_answer(units),
                checkpoint=_responses_steps(code),
            )
            return Recall(last, str(units))

        assert_case_holds(hold, bug)
