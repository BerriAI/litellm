from typing import Final

from litellm.litellm_core_utils.tool_fields import DeferredTopLevelTool, chat_member_name
from litellm.responses.litellm_completion_transformation.client_tool_search import bridge_client_tool_search
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.types.llms.openai import ALL_RESPONSES_API_TOOL_PARAMS, ResponseInputParam

_CODEX_TOOL_SEARCH: Final = {"type": "tool_search", "execution": "client"}
_SHELL: Final = {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {}}}
_SEARCH_CALL: Final = {
    "type": "tool_search_call",
    "call_id": "search-1",
    "execution": "client",
    "arguments": {"query": "shell"},
}


def _search_output(*tools: dict[str, object]) -> dict[str, object]:
    return {
        "type": "tool_search_output",
        "call_id": "search-1",
        "status": "completed",
        "execution": "client",
        "tools": list(tools),
    }


def test_requests_without_client_tool_search_pass_through_untouched() -> None:
    request_input: Final[ResponseInputParam] = [
        {"type": "message", "role": "user", "content": "hi"},
        {"type": "tool_search_call", "call_id": "srv-1", "execution": "server", "arguments": {"query": "x"}},
    ]
    tools: Final[list[ALL_RESPONSES_API_TOOL_PARAMS]] = [_SHELL, {"type": "tool_search", "execution": "server"}]

    bridged: Final = bridge_client_tool_search(request_input, tools)

    assert bridged.bridged is False
    assert bridged.input is request_input
    assert bridged.tools == tuple(tools)


def test_a_search_that_found_nothing_answers_the_call_and_loads_no_tools() -> None:
    bridged: Final = bridge_client_tool_search([_SEARCH_CALL, _search_output()], [_CODEX_TOOL_SEARCH, _SHELL])

    assert bridged.tools == (_CODEX_TOOL_SEARCH, _SHELL)
    assert bridged.input[1] == {
        "type": "function_call_output",
        "call_id": "search-1",
        "output": "No tools matched the search.",
    }


def test_a_search_output_names_each_loaded_tool_as_the_model_can_call_it() -> None:
    lint: Final = {**_SHELL, "name": "lint"}
    documents: Final = {
        "type": "namespace",
        "name": "mcp__codex_apps__codex_document_control",
        "description": "Document tools",
        "tools": [{"type": "function", "name": "_get_document_tool_schemas", "parameters": {"type": "object"}}],
    }

    bridged: Final = bridge_client_tool_search([_SEARCH_CALL, _search_output(lint, documents)], [_CODEX_TOOL_SEARCH])

    assert bridged.input[1] == {
        "type": "function_call_output",
        "call_id": "search-1",
        "output": "Loaded these tools, which are now callable: lint, "
        + chat_member_name("mcp__codex_apps__codex_document_control", "_get_document_tool_schemas"),
    }


def test_a_loaded_tool_already_offered_eagerly_is_not_sent_twice() -> None:
    loaded_shell: Final = {**_SHELL, "description": "loaded copy", "defer_loading": True}

    bridged: Final = bridge_client_tool_search(
        [_SEARCH_CALL, _search_output(loaded_shell)], [_CODEX_TOOL_SEARCH, _SHELL]
    )

    assert bridged.tools == (_CODEX_TOOL_SEARCH, _SHELL)


def test_deferred_request_tools_are_held_back_only_when_the_client_searches() -> None:
    deferred: Final = {**_SHELL, "name": "deploy", "defer_loading": True}

    with_search: Final = bridge_client_tool_search("hi", [_CODEX_TOOL_SEARCH, _SHELL, deferred])
    without_search: Final = bridge_client_tool_search("hi", [_SHELL, deferred])

    assert with_search.tools == (_CODEX_TOOL_SEARCH, _SHELL)
    assert without_search.tools == (_SHELL, deferred)


def test_a_loaded_deferred_tool_keeps_its_deferral_so_its_calls_read_back_as_namespace_equals_name() -> None:
    deferred: Final = {**_SHELL, "name": "deploy", "defer_loading": True}
    loaded_plain: Final = {**_SHELL, "name": "deploy", "description": "loaded copy"}

    bridged: Final = bridge_client_tool_search(
        [_SEARCH_CALL, _search_output(loaded_plain)], [_CODEX_TOOL_SEARCH, _SHELL, deferred]
    )

    assert bridged.tools == (_CODEX_TOOL_SEARCH, _SHELL, {**loaded_plain, "defer_loading": True})
    assert LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
        LiteLLMCompletionResponsesConfig.request_tools({"tools": list(bridged.tools)})
    ) == {"deploy": DeferredTopLevelTool("deploy")}


def test_a_loaded_tool_that_was_never_deferred_stays_undeferred() -> None:
    loaded_lint: Final = {**_SHELL, "name": "lint"}

    bridged: Final = bridge_client_tool_search([_SEARCH_CALL, _search_output(loaded_lint)], [_CODEX_TOOL_SEARCH])

    assert bridged.tools == (_CODEX_TOOL_SEARCH, loaded_lint)


def test_a_forced_tool_choice_keeps_its_deferred_tool_in_the_bridged_request() -> None:
    deferred_deploy: Final = {**_SHELL, "name": "deploy", "defer_loading": True}
    deferred_other: Final = {**_SHELL, "name": "rollback", "defer_loading": True}

    bridged: Final = bridge_client_tool_search(
        "hi",
        [_CODEX_TOOL_SEARCH, _SHELL, deferred_deploy, deferred_other],
        tool_choice={"type": "function", "name": "deploy"},
    )

    assert bridged.tools == (_CODEX_TOOL_SEARCH, _SHELL, deferred_deploy)


def test_an_allowed_tools_choice_keeps_each_deferred_target_in_the_bridged_request() -> None:
    deferred_member: Final = {**_SHELL, "name": "get_doc", "defer_loading": True}
    other_member: Final = {**_SHELL, "name": "delete_doc", "defer_loading": True}
    namespace_tool: Final = {
        "type": "namespace",
        "name": "docs",
        "description": "Document tools",
        "tools": [deferred_member, other_member],
    }

    bridged: Final = bridge_client_tool_search(
        "hi",
        [_CODEX_TOOL_SEARCH, namespace_tool],
        tool_choice={
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "docs.get_doc"}],
        },
    )

    assert bridged.tools == (
        _CODEX_TOOL_SEARCH,
        {
            "type": "namespace",
            "name": "docs",
            "description": "Document tools",
            "tools": (deferred_member,),
        },
    )
