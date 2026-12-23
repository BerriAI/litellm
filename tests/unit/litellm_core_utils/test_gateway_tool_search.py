import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.gateway_tool_search import (
    MAX_SEARCH_ROUNDS,
    SEARCH_FUNCTION_NAME,
    acompletion_with_tool_search,
    rank_tools,
    searchable_tools,
)
from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, Message, ModelResponse, Usage


def _function(name: str, description: str) -> Mapping[str, object]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": {"type": "object", "properties": {}}},
    }


GITHUB: Final = _function("github_create_issue", "Create a new issue in a GitHub repository")
SLACK: Final = _function("slack_send_message", "Send a message to a Slack channel")
JIRA: Final = _function("jira_get_project", "Get a Jira project by key")
TOOLS: Final = [{"type": "litellm_tool_search"}, GITHUB, SLACK, JIRA]
ASK: Final = [{"role": "user", "content": "file a bug on GitHub"}]


def _calls(*calls: tuple[str, Mapping[str, object]]) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id=f"call_{index}", function=Function(name=name, arguments=json.dumps(arguments))
                        )
                        for index, (name, arguments) in enumerate(calls)
                    ],
                ),
            )
        ],
        usage=Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
    )


def _text(content: str) -> ModelResponse:
    return ModelResponse(
        choices=[Choices(finish_reason="stop", message=Message(role="assistant", content=content))],
        usage=Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
    )


@dataclass
class _ScriptedModel:
    replies: Sequence[ModelResponse]
    sent: list[Mapping[str, object]] = field(default_factory=list)

    async def __call__(self, **kwargs: object) -> object:  # kwargs-ok: stands in for litellm.acompletion
        self.sent.append(kwargs)
        return self.replies[len(self.sent) - 1]

    def tool_names(self, round_index: int) -> list[str | None]:
        tools: Final = self.sent[round_index]["tools"]
        assert isinstance(tools, list)
        return [(tool.get("function") or {}).get("name") or tool.get("type") for tool in tools]


@pytest.mark.asyncio
async def test_the_model_starts_with_only_the_search_tool_and_calls_the_tool_it_found() -> None:
    model: Final = _ScriptedModel(
        [_calls((SEARCH_FUNCTION_NAME, {"query": "create github issue"})), _calls(("github_create_issue", {}))]
    )

    answer: Final = await acompletion_with_tool_search(
        {"model": "gpt-4o", "messages": ASK, "tools": TOOLS}, complete=model
    )

    assert isinstance(answer, ModelResponse)
    assert [call.function.name for call in answer.choices[0].message.tool_calls] == ["github_create_issue"]
    assert model.tool_names(0) == [SEARCH_FUNCTION_NAME]
    assert model.tool_names(1) == ["github_create_issue", SEARCH_FUNCTION_NAME]
    assert answer.usage.prompt_tokens == 200
    search_result: Final = model.sent[1]["messages"][-1]
    assert (search_result["role"], json.loads(search_result["content"])["loaded"][0]["name"]) == (
        "tool",
        "github_create_issue",
    )


@pytest.mark.asyncio
async def test_a_direct_answer_is_returned_as_is() -> None:
    model: Final = _ScriptedModel([_text("hello")])

    answer: Final = await acompletion_with_tool_search(
        {"model": "gpt-4o", "messages": ASK, "tools": TOOLS}, complete=model
    )

    assert (answer.choices[0].message.content, len(model.sent)) == ("hello", 1)


@pytest.mark.asyncio
async def test_tools_the_conversation_already_called_are_loaded_from_the_start() -> None:
    history: Final = [
        *ASK,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "slack_send_message", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sent"},
    ]
    model: Final = _ScriptedModel([_text("done")])

    await acompletion_with_tool_search({"model": "gpt-4o", "messages": history, "tools": TOOLS}, complete=model)

    assert model.tool_names(0) == ["slack_send_message", SEARCH_FUNCTION_NAME]


def test_tools_marked_not_deferred_and_non_function_tools_stay_loaded_without_the_flag() -> None:
    kept: Final = {**SLACK, "defer_loading": False}

    tools: Final = searchable_tools([{"type": "litellm_tool_search", "top_k": 2}, GITHUB, kept, {"type": "web_search"}])

    assert (tools.top_k, tools.deferred, tools.always) == (2, (GITHUB,), (SLACK, {"type": "web_search"}))


@pytest.mark.asyncio
async def test_search_stops_being_offered_after_the_round_limit() -> None:
    searching: Final = _calls((SEARCH_FUNCTION_NAME, {"query": "nothing matches this"}))
    model: Final = _ScriptedModel([*([searching] * MAX_SEARCH_ROUNDS), _text("gave up")])

    answer: Final = await acompletion_with_tool_search(
        {"model": "gpt-4o", "messages": ASK, "tools": TOOLS}, complete=model
    )

    assert answer.choices[0].message.content == "gave up"
    assert SEARCH_FUNCTION_NAME not in model.tool_names(MAX_SEARCH_ROUNDS)
    assert model.sent[1]["messages"][-1]["content"].startswith("No tools matched")


@pytest.mark.asyncio
async def test_a_real_tool_call_next_to_a_search_goes_back_without_the_search_call() -> None:
    history: Final = [
        *ASK,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "jira_get_project", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "PLAT"},
    ]
    model: Final = _ScriptedModel([_calls(("jira_get_project", {}), (SEARCH_FUNCTION_NAME, {"query": "slack"}))])

    answer: Final = await acompletion_with_tool_search(
        {"model": "gpt-4o", "messages": history, "tools": TOOLS}, complete=model
    )

    assert [call.function.name for call in answer.choices[0].message.tool_calls] == ["jira_get_project"]


def test_keyword_ranking_counts_query_words_and_drops_tools_that_match_none() -> None:
    assert rank_tools("send slack message", [GITHUB, SLACK, JIRA], 5) == (SLACK,)
    assert rank_tools("create github issue jira", [JIRA, GITHUB], 5) == (GITHUB, JIRA)


@pytest.mark.asyncio
async def test_acompletion_routes_the_marker_through_gateway_search_so_the_provider_never_sees_it() -> None:
    response: Final = await litellm.acompletion(
        model="gpt-4o", messages=ASK, tools=TOOLS, mock_response="no tool needed"
    )

    assert response.choices[0].message.content == "no tool needed"


@pytest.mark.asyncio
async def test_streaming_replays_the_final_answer_as_a_stream() -> None:
    stream: Final = await litellm.acompletion(
        model="gpt-4o", messages=ASK, tools=TOOLS, mock_response="streamed answer", stream=True
    )

    text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
    assert text == "streamed answer"
