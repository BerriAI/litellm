import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.llms.anthropic.common_utils import (
    ToolsWithoutStrict,
    is_anthropic_invalid_thinking_block_error,
    is_anthropic_missing_leading_thinking_error,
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


class _Rejection(TypedDict):
    status: ReadOnly[int]
    error_text: ReadOnly[str]


class _RetryCase(TypedDict):
    name: ReadOnly[str]
    status: ReadOnly[int]
    error_text: ReadOnly[str]
    thinking: ReadOnly[Mapping[str, object]]
    final_retry: NotRequired[ReadOnly[bool]]
    retried: ReadOnly[bool]
    stripped: ReadOnly[bool]


class _RetryTable(TypedDict):
    request: ReadOnly[Mapping[str, object]]
    stripped_request: ReadOnly[Mapping[str, object]]
    fully_stripped_request: ReadOnly[Mapping[str, object]]
    cases: ReadOnly[tuple[_RetryCase, ...]]


class _LeadingThinkingRetryCase(TypedDict):
    name: ReadOnly[str]
    error_text: ReadOnly[str]
    caller_messages: ReadOnly[tuple[Mapping[str, object], ...]]
    messages: ReadOnly[tuple[Mapping[str, object], ...]]
    context_management: NotRequired[ReadOnly[Mapping[str, object]]]
    retried_context_management: NotRequired[ReadOnly[Mapping[str, object]]]
    retried: ReadOnly[bool]


class _LeadingThinkingRetryTable(TypedDict):
    request: ReadOnly[Mapping[str, object]]
    thinking: ReadOnly[Mapping[str, object]]
    status: ReadOnly[int]
    cases: ReadOnly[tuple[_LeadingThinkingRetryCase, ...]]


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
    missing_leading_thinking_error: ReadOnly[tuple[_TextCase, ...]]
    http_error_retry: ReadOnly[_RetryTable]
    leading_thinking_retry: ReadOnly[_LeadingThinkingRetryTable]
    clear_thinking_retry: ReadOnly[_ClearThinkingRetryTable]
    claude_strict_tools_rejection: ReadOnly[tuple[_StrictRejectionCase, ...]]
    tools_without_strict: ReadOnly[tuple[_ToolsWithoutStrictCase, ...]]
    strict_tools_retry: ReadOnly[_StrictRetryTable]
    tool_use_id_retry: ReadOnly[_ToolUseIdRetryTable]


FIXTURE: Final = TypeAdapter(_Fixture).validate_json(FIXTURE_PATH.read_text())
RETRY: Final = FIXTURE["http_error_retry"]
LEADING_THINKING_RETRY: Final = FIXTURE["leading_thinking_retry"]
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
    "case", [pytest.param(case, id=case["name"]) for case in FIXTURE["missing_leading_thinking_error"]]
)
def test_missing_leading_thinking_errors_match_the_shared_cases(case: _TextCase) -> None:
    assert is_anthropic_missing_leading_thinking_error(case["error_text"]) is case["expected"]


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


def _rejection(case: _Rejection) -> httpx.HTTPStatusError:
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
        e=_rejection(case), request_data=copy.deepcopy(body), final_retry=case.get("final_retry", False)
    )

    assert retried is case["retried"]
    if not case["stripped"]:
        assert transformed == body
    elif is_anthropic_missing_leading_thinking_error(case["error_text"]):
        assert transformed == RETRY["fully_stripped_request"]
    else:
        assert transformed == {**RETRY["stripped_request"], "thinking": case["thinking"]}


@pytest.mark.parametrize(
    "config",
    [AnthropicMessagesConfig(), DeepSeekAnthropicMessagesConfig()],
    ids=["anthropic", "deepseek"],
)
@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in LEADING_THINKING_RETRY["cases"]])
def test_a_final_turn_without_leading_thinking_is_retried_only_when_the_strip_removed_its_opening_thinking(
    config: BaseAnthropicMessagesConfig, case: _LeadingThinkingRetryCase
) -> None:
    rejection: Final = _rejection({"status": LEADING_THINKING_RETRY["status"], "error_text": case["error_text"]})
    request: Final = {**LEADING_THINKING_RETRY["request"], "messages": list(case["messages"])}
    edits: Final = {"context_management": case["context_management"]} if "context_management" in case else {}
    kept_edits: Final = (
        {"context_management": case["retried_context_management"]} if "retried_context_management" in case else {}
    )
    body: Final = {**copy.deepcopy(request), **copy.deepcopy(edits), "thinking": LEADING_THINKING_RETRY["thinking"]}

    retried: Final = config.should_retry_anthropic_messages_on_http_error(
        e=rejection, litellm_params={}, request_body=body, caller_messages=case["caller_messages"]
    )
    retried_body: Final = (
        config.transform_anthropic_messages_request_on_http_error(e=rejection, request_data=copy.deepcopy(body))
        if retried
        else None
    )

    assert retried_body == ({**request, **kept_edits} if case["retried"] else None)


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
        **({"thinking": case["thinking"]} if case["stripped"] else {}),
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


def _signature_rejection(message_index: int) -> httpx.HTTPStatusError:
    request: Final = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return httpx.HTTPStatusError(
        "rejected",
        request=request,
        response=httpx.Response(
            400, text=f"messages.{message_index}.content.0: Invalid `signature` in `thinking` block", request=request
        ),
    )


def _thinking_then_tool_turn(first: bool, second: bool) -> list[dict[str, object]]:
    def opened(signature: str, kept: bool) -> list[dict[str, object]]:
        return [{"type": "thinking", "thinking": "plan", "signature": signature}] if kept else []

    return [
        {"role": "user", "content": "Say hi."},
        {"role": "assistant", "content": [*opened("first", first), {"type": "text", "text": "Hi!"}]},
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": [
                *opened("second", second),
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C"}]},
    ]


_THINKING_ENABLED: Final = {"type": "enabled", "budget_tokens": 2048}


@pytest.mark.parametrize(
    ("final_retry", "earlier_errors", "rejected_message", "kept_second", "thinking_after"),
    [
        pytest.param(
            True, (_signature_rejection(1),), 1, False, None, id="the-final-retry-after-a-strip-turns-thinking-off"
        ),
        pytest.param(False, (_signature_rejection(1),), 1, False, _THINKING_ENABLED, id="an-earlier-retry-keeps-it"),
        pytest.param(True, (), 1, True, _THINKING_ENABLED, id="the-first-strip-stays-targeted-on-the-final-retry"),
        pytest.param(True, (), 3, False, _THINKING_ENABLED, id="the-free-first-strip-of-the-opener-keeps-thinking"),
    ],
)
def test_only_a_second_thinking_retry_clears_every_block_and_only_the_final_one_turns_thinking_off(
    final_retry: bool,
    earlier_errors: tuple[httpx.HTTPStatusError, ...],
    rejected_message: int,
    kept_second: bool,
    thinking_after: Mapping[str, object] | None,
) -> None:
    body: Final = {"thinking": _THINKING_ENABLED, "messages": _thinking_then_tool_turn(True, True)}

    transformed: Final = AnthropicMessagesConfig().transform_anthropic_messages_request_on_http_error(
        e=_signature_rejection(rejected_message),
        request_data=copy.deepcopy(body),
        final_retry=final_retry,
        earlier_errors=earlier_errors,
        caller_messages=_thinking_then_tool_turn(True, True),
    )

    assert (transformed["messages"], transformed.get("thinking")) == (
        _thinking_then_tool_turn(False, kept_second),
        thinking_after,
    )


@pytest.mark.parametrize(
    ("earlier_errors", "retried"),
    [
        pytest.param((_signature_rejection(1),), True, id="after-an-earlier-strip-every-block-goes"),
        pytest.param((), False, id="the-first-rejection-stands"),
    ],
)
def test_a_rejection_naming_a_block_without_thinking_is_retried_only_after_an_earlier_strip(
    earlier_errors: tuple[httpx.HTTPStatusError, ...], retried: bool
) -> None:
    body: Final = {"thinking": _THINKING_ENABLED, "messages": _thinking_then_tool_turn(False, True)}

    assert (
        AnthropicMessagesConfig().should_retry_anthropic_messages_on_http_error(
            e=_signature_rejection(2),
            litellm_params={},
            request_body=body,
            caller_messages=_thinking_then_tool_turn(True, True),
            earlier_errors=earlier_errors,
        )
        is retried
    )
