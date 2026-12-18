from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial, reduce
from itertools import islice
from typing import Final

from typing_extensions import Self

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.prompt_templates.common_utils import invalid_type_message
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.llms.base_llm.chat.transformation import BaseLLMException

CALLER_MESSAGES_KWARG: Final = "_litellm_caller_messages"
_ABSENT: Final = object()
_ASSISTANT_ONLY_MESSAGE_KEYS: Final = frozenset(
    {"tool_calls", "function_call", "reasoning_content", "reasoning_items", "thinking_blocks", "refusal", "audio"}
)


class CallerMessages(tuple[object, ...]):
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class CallerPositions:
    positions: tuple[int, ...]
    of: int


def caller_positions(caller: Sequence[object], rewritten: Sequence[object]) -> CallerPositions | None:
    none_found: Final[tuple[int, ...] | None] = ()
    positions: Final = reduce(partial(_next_position, rewritten), caller, none_found)
    return None if positions is None else CallerPositions(positions, len(rewritten))


def _next_position(
    rewritten: Sequence[object], found: tuple[int, ...] | None, message: object
) -> tuple[int, ...] | None:
    if found is None:
        return None
    start: Final = found[-1] + 1 if found else 0
    position: Final = next((index for index in range(start, len(rewritten)) if rewritten[index] == message), None)
    return None if position is None else (*found, position)


def caller_messages_or(passed: object, messages: object) -> CallerMessages:
    arrived: Final = parts_of(messages)
    match passed:
        case CallerMessages():
            return passed
        case CallerPositions(positions=positions, of=of) if of == len(arrived):
            return CallerMessages(arrived[position] for position in positions)
        case _:
            return CallerMessages(arrived)


def effective_role(message: object) -> object:
    role: Final = message_field(message, "role")
    if role or not isinstance(message, Mapping):
        return role
    return "assistant" if any(key in message for key in _ASSISTANT_ONLY_MESSAGE_KEYS) else role


@dataclass(frozen=True, slots=True)
class MessageFieldFault:
    index: int
    role: object
    field: tuple[str | int, ...]
    value: object
    expected: str = "a string"
    earlier_holders: int = 0

    @property
    def path(self) -> str:
        steps: Final = "".join(f"[{step}]" if isinstance(step, int) else f".{step}" for step in self.field)
        return f"messages[{self.index}]{steps}"

    @property
    def message(self) -> str:
        return invalid_type_message(self.path, self.value, self.expected)

    def counted_in(self, messages: Sequence[object]) -> Self:
        return replace(self, earlier_holders=sum(map(self._is_held_by, messages[: self.index])))

    def located_in(self, caller_messages: Sequence[object]) -> Self:
        holders: Final = (index for index, message in enumerate(caller_messages) if self._is_held_by(message))
        caller_index: Final = next(islice(holders, self.earlier_holders, None), self.index)
        return replace(self, index=caller_index)

    def _is_held_by(self, message: object) -> bool:
        return effective_role(message) == self.role and reduce(_step_into, self.field, message) == self.value


def _step_into(node: object, step: str | int) -> object:
    if node is _ABSENT:
        return _ABSENT
    if isinstance(step, str):
        mapping: Final = as_str_mapping(node)
        return mapping.get(step) if mapping is not None else getattr(node, step, _ABSENT)
    parts: Final = parts_of(node)
    return parts[step] if step < len(parts) else _ABSENT


class MessageFieldError(BaseLLMException):
    def __init__(self, fault: MessageFieldFault) -> None:
        super().__init__(status_code=400, message=fault.message)  # pyright: ignore[reportUnknownMemberType]  # BaseLLMException.__init__ types headers and body as bare dicts
        self.fault: Final = fault

    def located_in(self, caller_messages: Sequence[object]) -> Self:
        return type(self)(self.fault.located_in(caller_messages))


class DescribedMessageError(BadRequestError):
    def __init__(self, fault: MessageFieldFault, detail: str, model: str, llm_provider: str) -> None:
        super().__init__(
            message=f"Invalid Message the {fault.role} message at index {fault.index} {detail}",
            model=model,
            llm_provider=llm_provider,
        )
        self.fault: Final = fault
        self.detail: Final = detail
        self.described_model: Final = model
        self.described_provider: Final = llm_provider

    def located_in(self, caller_messages: Sequence[object]) -> Self:
        return type(self)(
            self.fault.located_in(caller_messages), self.detail, self.described_model, self.described_provider
        )


def named_for_caller(error: Exception, caller_messages: Sequence[object]) -> Exception:
    match error:
        case MessageFieldError() | DescribedMessageError():
            return error.located_in(caller_messages)
        case _:
            return error
