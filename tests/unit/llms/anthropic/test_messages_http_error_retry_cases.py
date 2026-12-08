import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.llms.anthropic.common_utils import (
    ToolsWithoutStrict,
    is_anthropic_invalid_thinking_block_error,
    is_anthropic_thinking_binding_mismatch_error,
    is_claude_strict_tools_rejection,
    tools_without_strict,
)
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig
from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig

FIXTURE_PATH: Final = (
    Path(__file__).parents[4] / "litellm/rust/crates/llms/tests/fixtures/anthropic_messages_http_error_retry.json"
)


class _TextCase(TypedDict):
    name: ReadOnly[str]
    error_text: ReadOnly[str]
    expected: ReadOnly[bool]


class _RetryCase(TypedDict):
    name: ReadOnly[str]
    status: ReadOnly[int]
    error_text: ReadOnly[str]
    thinking: ReadOnly[Mapping[str, object]]
    retried: ReadOnly[bool]
    stripped: ReadOnly[bool]


class _RetryTable(TypedDict):
    request: ReadOnly[Mapping[str, object]]
    stripped_request: ReadOnly[Mapping[str, object]]
    cases: ReadOnly[tuple[_RetryCase, ...]]


class _ClearThinkingRetryCase(TypedDict):
    name: ReadOnly[str]
    context_management: ReadOnly[object]
    keeps_thinking: ReadOnly[bool]
    thinking_blocks: ReadOnly[bool]
    retried: ReadOnly[bool]


class _ClearThinkingRetryTable(TypedDict):
    status: ReadOnly[int]
    error_text: ReadOnly[str]
    thinking: ReadOnly[Mapping[str, object]]
    cases: ReadOnly[tuple[_ClearThinkingRetryCase, ...]]


class _StrictRejectionCase(TypedDict):
    name: ReadOnly[str]
    status: ReadOnly[int]
    error_text: ReadOnly[str]
    expected: ReadOnly[bool]


class _ToolsWithoutStrictExpected(TypedDict):
    tools: ReadOnly[tuple[Mapping[str, object], ...]]
    dropped_count: ReadOnly[int]


class _ToolsWithoutStrictCase(TypedDict):
    name: ReadOnly[str]
    tools: ReadOnly[object]
    expected: ReadOnly[_ToolsWithoutStrictExpected | None]


class _StrictRetryCase(TypedDict):
    name: ReadOnly[str]
    status: ReadOnly[int]
    error_text: ReadOnly[str]
    thinking: ReadOnly[Mapping[str, object]]
    drops_unsupported_params: ReadOnly[bool]
    retried: ReadOnly[bool]
    stripped: ReadOnly[bool]
    strict_dropped: ReadOnly[bool]


class _StrictRetryTable(TypedDict):
    tools: ReadOnly[tuple[Mapping[str, object], ...]]
    tools_without_strict: ReadOnly[tuple[Mapping[str, object], ...]]
    dropped: ReadOnly[int]
    cases: ReadOnly[tuple[_StrictRetryCase, ...]]


class _ToolUseIdRetryCase(TypedDict):
    name: ReadOnly[str]
    status: ReadOnly[int]
    error_text: ReadOnly[str]
    renamable: ReadOnly[bool]
    retried: ReadOnly[bool]


class _ToolUseIdRetryTable(TypedDict):
    messages: ReadOnly[tuple[Mapping[str, object], ...]]
    renamed_messages: ReadOnly[tuple[Mapping[str, object], ...]]
    cases: ReadOnly[tuple[_ToolUseIdRetryCase, ...]]


class _Fixture(TypedDict):
    invalid_thinking_block_error: ReadOnly[tuple[_TextCase, ...]]
    thinking_binding_mismatch_error: ReadOnly[tuple[_TextCase, ...]]
    http_error_retry: ReadOnly[_RetryTable]
    clear_thinking_retry: ReadOnly[_ClearThinkingRetryTable]
    claude_strict_tools_rejection: ReadOnly[tuple[_StrictRejectionCase, ...]]
    tools_without_strict: ReadOnly[tuple[_ToolsWithoutStrictCase, ...]]
    strict_tools_retry: ReadOnly[_StrictRetryTable]
    tool_use_id_retry: ReadOnly[_ToolUseIdRetryTable]


FIXTURE: Final = TypeAdapter(_Fixture).validate_json(FIXTURE_PATH.read_text())
RETRY: Final = FIXTURE["http_error_retry"]
CLEAR_THINKING_RETRY: Final = FIXTURE["clear_thinking_retry"]
STRICT_RETRY: Final = FIXTURE["strict_tools_retry"]
TOOL_USE_ID_RETRY: Final = FIXTURE["tool_use_id_retry"]


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=case["name"]) for case in FIXTURE["invalid_thinking_block_error"]]
)
def test_invalid_thinking_block_errors_match_the_shared_cases(case: _TextCase) -> None:
    assert is_anthropic_invalid_thinking_block_error(case["error_text"]) is case["expected"]


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=case["name"]) for case in FIXTURE["thinking_binding_mismatch_error"]]
)
def test_binding_mismatch_errors_match_the_shared_cases(case: _TextCase) -> None:
    assert is_anthropic_thinking_binding_mismatch_error(case["error_text"]) is case["expected"]


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=case["name"]) for case in FIXTURE["claude_strict_tools_rejection"]]
)
def test_strict_tools_rejections_match_the_shared_cases(case: _StrictRejectionCase) -> None:
    assert is_claude_strict_tools_rejection(case["status"], case["error_text"]) is case["expected"]


@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in FIXTURE["tools_without_strict"]])
def test_tools_without_strict_matches_the_shared_cases(case: _ToolsWithoutStrictCase) -> None:
    expected: Final = case["expected"]

    assert tools_without_strict(copy.deepcopy(case["tools"])) == (
        None
        if expected is None
        else ToolsWithoutStrict(tools=tuple(expected["tools"]), dropped_count=expected["dropped_count"])
    )


def _rejection(
    case: _RetryCase | _StrictRetryCase | _ClearThinkingRetryTable | _ToolUseIdRetryCase,
) -> httpx.HTTPStatusError:
    request: Final = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return httpx.HTTPStatusError(
        "rejected",
        request=request,
        response=httpx.Response(case["status"], text=case["error_text"], request=request),
    )


@pytest.mark.parametrize(
    "config",
    [AnthropicMessagesConfig(), DeepSeekAnthropicMessagesConfig()],
    ids=["anthropic", "deepseek"],
)
@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in RETRY["cases"]])
def test_the_http_error_retry_matches_the_shared_cases(config: BaseAnthropicMessagesConfig, case: _RetryCase) -> None:
    body: Final = {**copy.deepcopy(RETRY["request"]), "thinking": case["thinking"]}

    retried: Final = config.should_retry_anthropic_messages_on_http_error(
        e=_rejection(case), litellm_params={}, request_body=body
    )
    transformed: Final = config.transform_anthropic_messages_request_on_http_error(
        e=_rejection(case), request_data=copy.deepcopy(body)
    )

    assert retried is case["retried"]
    assert transformed == (RETRY["stripped_request"] if case["stripped"] else body)


def test_a_tool_turn_that_must_open_with_thinking_is_retried_with_thinking_off() -> None:
    rejection: Final = _rejection(
        next(case for case in RETRY["cases"] if case["name"] == "tool_turn_must_start_with_thinking")
    )
    pending_tool_turn: Final = {
        "model": "claude-opus-4-1",
        "max_tokens": 4096,
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C and sunny"}],
            },
        ],
    }
    body: Final = {**copy.deepcopy(pending_tool_turn), "thinking": {"type": "enabled", "budget_tokens": 1024}}
    config: Final = AnthropicMessagesConfig()

    retried: Final = config.should_retry_anthropic_messages_on_http_error(
        e=rejection, litellm_params={}, request_body=body
    )
    transformed: Final = config.transform_anthropic_messages_request_on_http_error(
        e=rejection, request_data=copy.deepcopy(body)
    )

    assert retried is True
    assert transformed == pending_tool_turn


@pytest.mark.parametrize(
    "config",
    [AnthropicMessagesConfig(), DeepSeekAnthropicMessagesConfig()],
    ids=["anthropic", "deepseek"],
)
@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in CLEAR_THINKING_RETRY["cases"]])
def test_the_http_error_retry_keeps_thinking_for_a_clear_thinking_edit_like_the_shared_cases(
    config: BaseAnthropicMessagesConfig, case: _ClearThinkingRetryCase
) -> None:
    body: Final = {
        **copy.deepcopy(RETRY["request"] if case["thinking_blocks"] else RETRY["stripped_request"]),
        "thinking": CLEAR_THINKING_RETRY["thinking"],
        "context_management": copy.deepcopy(case["context_management"]),
    }
    kept_thinking: Final = {"thinking": CLEAR_THINKING_RETRY["thinking"]} if case["keeps_thinking"] else {}

    retried: Final = config.should_retry_anthropic_messages_on_http_error(
        e=_rejection(CLEAR_THINKING_RETRY), litellm_params={}, request_body=body
    )
    transformed: Final = config.transform_anthropic_messages_request_on_http_error(
        e=_rejection(CLEAR_THINKING_RETRY), request_data=copy.deepcopy(body)
    )

    assert retried is case["retried"]
    assert transformed == {
        **RETRY["stripped_request"],
        "context_management": case["context_management"],
        **kept_thinking,
    }


@pytest.mark.parametrize(
    "config",
    [AnthropicMessagesConfig(), DeepSeekAnthropicMessagesConfig()],
    ids=["anthropic", "deepseek"],
)
@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in STRICT_RETRY["cases"]])
def test_the_strict_tools_retry_matches_the_shared_cases(
    monkeypatch: pytest.MonkeyPatch, config: BaseAnthropicMessagesConfig, case: _StrictRetryCase
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    body: Final = {
        **copy.deepcopy(RETRY["request"]),
        "thinking": case["thinking"],
        "tools": copy.deepcopy(list(STRICT_RETRY["tools"])),
    }
    expected: Final = {
        **copy.deepcopy(RETRY["stripped_request"] if case["stripped"] else body),
        "tools": list(STRICT_RETRY["tools_without_strict"] if case["strict_dropped"] else STRICT_RETRY["tools"]),
    }

    retried: Final = config.should_retry_anthropic_messages_on_http_error(
        e=_rejection(case), litellm_params={"drop_params": case["drops_unsupported_params"]}, request_body=body
    )
    transformed: Final = config.transform_anthropic_messages_request_on_http_error(
        e=_rejection(case), request_data=copy.deepcopy(body)
    )

    assert retried is case["retried"]
    assert transformed == expected


@pytest.mark.parametrize(
    "config",
    [AnthropicMessagesConfig(), DeepSeekAnthropicMessagesConfig()],
    ids=["anthropic", "deepseek"],
)
@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in TOOL_USE_ID_RETRY["cases"]])
def test_the_tool_use_id_retry_matches_the_shared_cases(
    config: BaseAnthropicMessagesConfig, case: _ToolUseIdRetryCase
) -> None:
    sent_messages: Final = TOOL_USE_ID_RETRY["messages"] if case["renamable"] else TOOL_USE_ID_RETRY["renamed_messages"]
    body: Final = {**copy.deepcopy(RETRY["request"]), "messages": copy.deepcopy(list(sent_messages))}

    retried: Final = config.should_retry_anthropic_messages_on_http_error(
        e=_rejection(case), litellm_params={}, request_body=body
    )
    transformed: Final = config.transform_anthropic_messages_request_on_http_error(
        e=_rejection(case), request_data=copy.deepcopy(body)
    )

    assert retried is case["retried"]
    assert transformed == (
        {**body, "messages": list(TOOL_USE_ID_RETRY["renamed_messages"])} if case["retried"] else body
    )
