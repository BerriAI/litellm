import json
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.types.utils import Message

from litellm.exceptions import UnsupportedParamsError
from litellm.responses.litellm_completion_transformation.claude_hosted_tools import (
    claude_computer_member_call,
    openai_computer_call,
    with_computer_calls_as_declared,
    stored_claude_reply_to_replay,
)
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig

_COMPUTER_USE_PREVIEW_REQUEST: Final = {
    "tools": [{"type": "computer_use_preview", "display_width": 1024, "display_height": 768, "environment": "linux"}]
}

def _openai_action(member: str, member_input: Mapping[str, object]) -> dict[str, object]:
    computer_call: Final = openai_computer_call("toolu_1", member, json.dumps(member_input), "completed")
    assert computer_call is not None
    return computer_call.action.model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "member, member_input",
    [
        ("screenshot", {}),
        ("type", {"text": "hello world"}),
        ("key", {"text": "ctrl+shift+Return"}),
        ("key", {"text": "a"}),
        ("left_click", {"coordinate": [10, 20]}),
        ("right_click", {"coordinate": [10, 20], "text": "shift"}),
        ("middle_click", {"coordinate": [10, 20]}),
        ("double_click", {"coordinate": [10, 20], "text": "alt"}),
        ("mouse_move", {"coordinate": [10, 20]}),
        ("left_click_drag", {"start_coordinate": [1, 2], "coordinate": [30, 40]}),
        ("scroll", {"coordinate": [10, 20], "scroll_direction": "down", "scroll_amount": 3}),
        ("scroll", {"coordinate": [10, 20], "scroll_direction": "up", "scroll_amount": 2}),
        ("scroll", {"coordinate": [10, 20], "scroll_direction": "left", "scroll_amount": 1}),
        ("scroll", {"coordinate": [10, 20], "scroll_direction": "right", "scroll_amount": 4, "text": "shift"}),
    ],
)
def test_claude_member_call_survives_the_trip_through_an_openai_computer_call(
    member: str, member_input: Mapping[str, object]
) -> None:
    assert claude_computer_member_call(_openai_action(member, member_input)) == (member, member_input)


def test_scroll_amount_in_wheel_clicks_becomes_a_pixel_distance_in_the_scroll_direction() -> None:
    down: Final = _openai_action("scroll", {"coordinate": [5, 5], "scroll_direction": "down", "scroll_amount": 2})
    up: Final = _openai_action("scroll", {"coordinate": [5, 5], "scroll_direction": "up", "scroll_amount": 2})

    assert down["scroll_x"] == up["scroll_x"] == 0
    assert down["scroll_y"] == -up["scroll_y"] > 0


def test_xdotool_key_names_become_openai_key_names_and_back() -> None:
    keypress: Final = _openai_action("key", {"text": "ctrl+Return"})

    assert keypress == {"type": "keypress", "keys": ["CTRL", "ENTER"]}
    assert claude_computer_member_call({"type": "keypress", "keys": ["ctrl", "enter"]}) == (
        "key",
        {"text": "ctrl+Return"},
    )


def test_a_replayed_wait_waits_a_fixed_second_since_openai_wait_has_no_duration() -> None:
    assert _openai_action("wait", {"duration": 5}) == {"type": "wait"}
    assert claude_computer_member_call({"type": "wait"}) == ("wait", {"duration": 1})


def test_a_diagonal_openai_scroll_keeps_its_dominant_axis_and_at_least_one_wheel_click() -> None:
    assert claude_computer_member_call({"type": "scroll", "x": 1, "y": 2, "scroll_x": 30, "scroll_y": -40}) == (
        "scroll",
        {"coordinate": [1, 2], "scroll_direction": "up", "scroll_amount": 1},
    )
    assert claude_computer_member_call({"type": "scroll", "x": 1, "y": 2, "scroll_x": 250, "scroll_y": 0}) == (
        "scroll",
        {"coordinate": [1, 2], "scroll_direction": "right", "scroll_amount": 2},
    )


@pytest.mark.parametrize(
    "member, member_input",
    [
        ("left_click", {}),
        ("scroll", {"coordinate": [1, 2]}),
        ("left_click_drag", {"coordinate": [1, 2]}),
        ("type", {}),
        ("zoom", {"region": [0, 0, 10, 10]}),
    ],
)
def test_member_call_with_no_openai_action_gives_no_computer_call(
    member: str, member_input: Mapping[str, object]
) -> None:
    assert openai_computer_call("toolu_1", member, json.dumps(member_input), "completed") is None


def test_malformed_member_arguments_give_no_computer_call() -> None:
    assert openai_computer_call("toolu_1", "left_click", '{"coordinate": "top left"}', "completed") is None


@pytest.mark.parametrize(
    "action",
    [
        {"type": "click", "button": "back", "x": 1, "y": 2},
        {"type": "drag", "path": [{"x": 1, "y": 2}]},
        {"type": "teleport"},
        None,
    ],
    ids=["back_button", "single_point_drag", "unknown_type", "missing"],
)
def test_computer_call_claude_cannot_run_answers_400_only_when_claude_gets_computer_use(action: object) -> None:
    history: Final = [
        {"type": "message", "role": "user", "content": "Go back a page"},
        {"type": "computer_call", "call_id": "call_1", "action": action, "pending_safety_checks": [], "status": "completed"},
    ]

    with pytest.raises(UnsupportedParamsError) as rejected:
        LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="claude-sonnet-5-5",
            input=history,
            responses_api_request=_COMPUTER_USE_PREVIEW_REQUEST,
            custom_llm_provider="anthropic",
        )
    without_computer_use: Final = (
        LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="claude-sonnet-5-5", input=history, responses_api_request={}, custom_llm_provider="anthropic"
        )
    )
    read: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=history, responses_api_request={}
    )
    gemini_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini-3.8-flash", input=history, responses_api_request={}, custom_llm_provider="gemini"
    )

    assert rejected.value.status_code == 400
    assert [message.get("role") for message in without_computer_use["messages"]] == ["user"]
    assert [message.get("role") for message in read] == ["user"]
    assert [message.get("role") for message in gemini_request["messages"]] == ["user"]


def test_computer_call_claude_cannot_run_is_dropped_under_drop_params() -> None:
    history: Final = [
        {"type": "message", "role": "user", "content": "Go back a page"},
        {
            "type": "computer_call",
            "call_id": "call_1",
            "action": {"type": "click", "button": "back", "x": 1, "y": 2},
            "pending_safety_checks": [],
            "status": "completed",
        },
    ]

    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="claude-sonnet-5-5",
        input=history,
        responses_api_request=_COMPUTER_USE_PREVIEW_REQUEST,
        custom_llm_provider="anthropic",
        drop_params=True,
    )

    assert [message.get("role") for message in request["messages"]] == ["user"]


_PROGRAMMATIC_CALLER: Final = {"type": "code_execution_20260521", "tool_id": "srvtoolu_1"}


def _assistant_calling_computer(arguments: Mapping[str, object]) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "computer", "arguments": json.dumps(arguments)}}
        ],
    }


@pytest.mark.parametrize(
    ("arguments", "sent_call"),
    [
        (
            {"action": "left_click", "coordinate": [1, 2]},
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "left_click", "arguments": json.dumps({"coordinate": [1, 2]})},
                "provider_specific_fields": {"toolset_name": "computer"},
            },
        ),
        (
            {"action": "lookup_order", "order": 7},
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "computer", "arguments": json.dumps({"action": "lookup_order", "order": 7})},
            },
        ),
    ],
    ids=["computer_action", "action_the_toolset_lacks"],
)
def test_a_toolset_request_rewrites_only_saved_calls_whose_action_the_toolset_runs(
    arguments: Mapping[str, object], sent_call: Mapping[str, object]
) -> None:
    request: Final = {
        "tools": [{"type": "computer_toolset_20260801"}],
        "messages": [{"role": "user", "content": "go"}, _assistant_calling_computer(arguments)],
    }

    sent: Final = with_computer_calls_as_declared(request)

    assert sent["messages"][1]["tool_calls"] == [sent_call]


@pytest.mark.parametrize(("replays_to_claude", "sent_caller"), [(True, _PROGRAMMATIC_CALLER), (False, None)])
def test_a_stored_claude_tool_call_keeps_its_caller_only_on_a_turn_that_goes_back_to_claude(
    replays_to_claude: bool, sent_caller: Mapping[str, object] | None
) -> None:
    stored: Final = Message(
        role="assistant",
        content=None,
        tool_calls=[
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "lookup_order", "arguments": "{}"},
                "caller": dict(_PROGRAMMATIC_CALLER),
            }
        ],
    )

    replayed: Final = stored_claude_reply_to_replay(stored, False, frozenset(), replays_to_claude)

    assert replayed is not None and replayed.tool_calls
    assert getattr(replayed.tool_calls[0], "caller", None) == sent_caller
