from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from litellm.types.utils import ModelResponseStream, StreamingChoices

PROVIDER_FIELDS_RESENT_WHOLE: Final = frozenset(
    {
        "web_search_results",
        "web_search_calls",
        "server_tool_calls",
        "tool_results",
        "code_interpreter_results",
        "compaction_blocks",
    }
)

_NOTHING_HELD: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class UnsentSnapshots:
    by_choice: Mapping[int, Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class _ChoiceStep:
    held: Mapping[str, object]
    choice: StreamingChoices


def send_snapshots_on_finish(
    unsent: UnsentSnapshots, chunk: ModelResponseStream
) -> tuple[UnsentSnapshots, ModelResponseStream]:
    if not unsent.by_choice and not any(map(_carries_a_resent_field, chunk.choices)):
        return unsent, chunk
    steps: Final = tuple(_step(unsent.by_choice.get(choice.index, _NOTHING_HELD), choice) for choice in chunk.choices)
    if all(step.choice is choice for step, choice in zip(steps, chunk.choices, strict=True)):
        return unsent, chunk
    held_by_choice: Final = {**unsent.by_choice, **{step.choice.index: step.held for step in steps}}
    return (
        UnsentSnapshots(MappingProxyType({index: held for index, held in held_by_choice.items() if held})),
        chunk.model_copy(update={"choices": [step.choice for step in steps]}),
    )


def _carries_a_resent_field(choice: StreamingChoices) -> bool:
    fields: Final = choice.delta.provider_specific_fields
    return bool(fields) and not PROVIDER_FIELDS_RESENT_WHOLE.isdisjoint(fields)


def _step(held: Mapping[str, object], choice: StreamingChoices) -> _ChoiceStep:
    fields: Final[Mapping[str, object]] = choice.delta.provider_specific_fields or _NOTHING_HELD
    if choice.finish_reason is not None:
        return _ChoiceStep(_NOTHING_HELD, _with_fields(choice, {**held, **fields}) if held else choice)
    resent: Final = {key: value for key, value in fields.items() if key in PROVIDER_FIELDS_RESENT_WHOLE}
    if not resent:
        return _ChoiceStep(held, choice)
    kept: Final = {key: value for key, value in fields.items() if key not in PROVIDER_FIELDS_RESENT_WHOLE}
    return _ChoiceStep({**held, **resent}, _with_fields(choice, kept))


def _with_fields(choice: StreamingChoices, fields: Mapping[str, object]) -> StreamingChoices:
    delta: Final = choice.delta.model_copy(update={"provider_specific_fields": dict(fields) or None})
    return choice.model_copy(update={"delta": delta})
