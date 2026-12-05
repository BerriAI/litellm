from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from typing import Final

from typing_extensions import Self

from litellm.litellm_core_utils.prompt_templates.common_utils import invalid_type_message
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.llms.base_llm.chat.transformation import BaseLLMException

CALLER_MESSAGES_KWARG: Final = "_litellm_caller_messages"
_ABSENT: Final = object()


@dataclass(frozen=True, slots=True)
class MessageFieldFault:
    index: int
    field: tuple[str | int, ...]
    value: object
    expected: str = "a string"

    @property
    def message(self) -> str:
        steps: Final = "".join(f"[{step}]" if isinstance(step, int) else f".{step}" for step in self.field)
        return invalid_type_message(f"messages[{self.index}]{steps}", self.value, self.expected)

    def located_in(self, caller_messages: Sequence[object]) -> Self:
        caller_index: Final = next(
            (index for index, message in enumerate(caller_messages) if self._is_held_by(message)), self.index
        )
        return replace(self, index=caller_index)

    def _is_held_by(self, message: object) -> bool:
        return reduce(_step_into, self.field, message) == self.value


def _step_into(node: object, step: str | int) -> object:
    if node is _ABSENT:
        return _ABSENT
    if isinstance(step, str):
        return message_field(node, step)
    parts: Final = parts_of(node)
    return parts[step] if step < len(parts) else _ABSENT


class MessageFieldError(BaseLLMException):
    def __init__(self, fault: MessageFieldFault) -> None:
        super().__init__(status_code=400, message=fault.message)  # pyright: ignore[reportUnknownMemberType]  # BaseLLMException.__init__ types headers and body as bare dicts
        self.fault: Final = fault

    def located_in(self, caller_messages: Sequence[object]) -> Self:
        return type(self)(self.fault.located_in(caller_messages))


def named_for_caller(error: Exception, caller_messages: Sequence[object]) -> Exception:
    if isinstance(error, MessageFieldError):
        return error.located_in(caller_messages)
    return error
