from typing import Final

from litellm.litellm_core_utils.prompt_templates.message_field_fault import MessageFieldFault


def test_a_fault_the_caller_never_sent_keeps_the_index_litellm_checked() -> None:
    fault: Final = MessageFieldFault(index=2, field=("role",), value=["user"])

    located: Final = fault.located_in(({"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}))

    assert located.message == "Invalid type for 'messages[2].role': expected a string, got list"
