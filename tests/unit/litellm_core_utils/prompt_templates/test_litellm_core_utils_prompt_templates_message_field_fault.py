from typing import Final

from litellm.litellm_core_utils.prompt_templates.message_field_fault import (
    MessageFieldFault,
    caller_messages_or,
    caller_positions,
)


def test_a_fault_the_caller_never_sent_keeps_the_index_litellm_checked() -> None:
    fault: Final = MessageFieldFault(index=2, role=["user"], field=("role",), value=["user"])

    located: Final = fault.located_in(({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}))

    assert located.message == "Invalid type for 'messages[2].role': expected a string, got list"


def test_a_caller_turn_with_fewer_content_parts_is_skipped_not_indexed_past_its_end() -> None:
    fault: Final = MessageFieldFault(index=0, role="user", field=("content", 1, "type"), value="txt")

    located: Final = fault.located_in(
        (
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "user", "content": "Go on"},
            {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "txt"}]},
        )
    )

    assert located.path == "messages[2].content[1].type"


def test_a_fault_on_a_later_holder_of_the_same_value_names_the_callers_later_holder() -> None:
    accepted: Final = {"role": "tool", "name": "lookup", "tool_call_id": ["call_1"], "content": "found"}
    rejected: Final = {"role": "tool", "tool_call_id": ["call_1"], "content": "found again"}
    caller: Final = ({"role": "user", "content": "Find it"}, accepted, rejected)
    checked: Final = ({"role": "system", "content": "Be brief."}, *caller)

    fault: Final = MessageFieldFault(index=3, role="tool", field=("tool_call_id",), value=["call_1"])

    assert fault.counted_in(checked).located_in(caller).path == "messages[2].tool_call_id"


def test_caller_positions_stop_applying_once_a_later_step_changes_the_message_count() -> None:
    caller: Final = ({"role": ["user"], "content": "Go on"}, {"role": "user", "content": "Hi"})
    templated: Final = ({"role": "system", "content": "Answer in one word."}, *caller)
    positions: Final = caller_positions(caller, templated)

    kept: Final = MessageFieldFault(index=1, role=["user"], field=("role",), value=["user"]).located_in(
        caller_messages_or(positions, templated)
    )
    with_another_turn: Final = MessageFieldFault(index=2, role=["user"], field=("role",), value=["user"]).located_in(
        caller_messages_or(positions, ({"role": "system", "content": "Stay on topic."}, *templated))
    )

    assert kept.path == "messages[0].role"
    assert with_another_turn.path == "messages[2].role"


def test_caller_positions_are_dropped_when_a_step_rewrote_one_of_the_callers_messages() -> None:
    caller: Final = ({"role": "system", "content": "Be brief."}, {"role": ["user"], "content": "Go on"})
    merged: Final = ({"role": ["user"], "content": "Be brief.\nGo on"},)
    positions: Final = caller_positions(caller, merged)

    fault: Final = MessageFieldFault(index=0, role=["user"], field=("role",), value=["user"]).located_in(
        caller_messages_or(positions, merged)
    )

    assert positions is None
    assert fault.path == "messages[0].role"
