from typing import Final

from litellm.litellm_core_utils.prompt_templates.message_field_fault import MessageFieldFault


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
