import json
from collections.abc import AsyncIterator, Awaitable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.exceptions import ModifyResponseException
from litellm.litellm_core_utils.guardrail_load_balancing import GuardrailPicks, proxy_load_balanced_callbacks

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks
    from litellm.types.utils import GenericGuardrailAPIInputs

_DEFAULT_VIOLATION_MESSAGE: Final = "I'm sorry, that request was blocked by the content filter."
BLOCKED_TOOL_OUTPUT: Final = json.dumps({"error": "Tool output blocked by content policy"})
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_JSON_ARRAY: Final = TypeAdapter(tuple[object, ...])
_TEXTS: Final = TypeAdapter(tuple[str, ...])
_TYPED_TEXT_PART_TYPES: Final = frozenset({"input_text", "output_text", "text"})
_InstructionsContainer: TypeAlias = Literal["session", "response"]


@dataclass(frozen=True, slots=True)
class RealtimeGuardrailBlock:
    message: str
    ends_session_on_violation: bool
    end_session_after_n_fails: int | None

    def ends_session(self, violation_count: int) -> bool:
        return self.ends_session_on_violation or (
            self.end_session_after_n_fails is not None and violation_count >= self.end_session_after_n_fails
        )


@dataclass(frozen=True, slots=True)
class RealtimeGuardrailRewrite:
    texts: tuple[str, ...]


RealtimeGuardrailVerdict: TypeAlias = RealtimeGuardrailBlock | RealtimeGuardrailRewrite | None


@dataclass(frozen=True, slots=True)
class RealtimeGuardrailUnavailable:
    pass


@dataclass(frozen=True, slots=True)
class RealtimeMessageText:
    role: str
    texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RealtimeToolOutput:
    texts: tuple[str, ...]
    sanitized_event: str


@dataclass(frozen=True, slots=True)
class RealtimeInstructions:
    texts: tuple[str, ...]


RealtimeGuardedItem: TypeAlias = RealtimeMessageText | RealtimeToolOutput | RealtimeInstructions


@dataclass(frozen=True, slots=True)
class _InstructionsField:
    text: str


@dataclass(frozen=True, slots=True)
class _PromptVariableField:
    name: str
    text: str


_InstructionField: TypeAlias = _InstructionsField | _PromptVariableField


def _json_object(value: object) -> Mapping[str, object] | None:
    try:
        return _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return None


def _turn_copy(value: object) -> object:
    mapping: Final = _json_object(value)
    return value if mapping is None else dict(mapping)


def _typed_text(part: object) -> str | None:
    part_object: Final = _json_object(part)
    if part_object is None or part_object.get("type") not in _TYPED_TEXT_PART_TYPES:
        return None
    text: Final[object] = part_object.get("text", "")
    return text if isinstance(text, str) else None


def _content_parts(content: object) -> Sequence[object]:
    return _JSON_ARRAY.validate_python(content) if isinstance(content, list) else ()


def _typed_texts(content: object) -> tuple[str, ...]:
    return tuple(text for text in map(_typed_text, _content_parts(content)) if text is not None)


def _with_text(part: object, text: str | None) -> object:
    part_object: Final = _json_object(part)
    return part if text is None or part_object is None else {**part_object, "text": text}


def _tool_output(client_event: Mapping[str, object], item: Mapping[str, object]) -> RealtimeToolOutput | None:
    output: Final[object] = item.get("output", "")
    text: Final = output if isinstance(output, str) else json.dumps(output)
    if not text:
        return None
    sanitized_event: Final = json.dumps({**client_event, "item": {**item, "output": BLOCKED_TOOL_OUTPUT}})
    return RealtimeToolOutput(texts=(text,), sanitized_event=sanitized_event)


def _prompt_variable_text(value: object) -> str | None:
    if isinstance(value, str):
        return value
    variable: Final = _json_object(value)
    if variable is None or variable.get("type") != "input_text":
        return None
    text: Final[object] = variable.get("text")
    return text if isinstance(text, str) else None


def _prompt_variables(settings: Mapping[str, object]) -> Mapping[str, object]:
    prompt: Final = _json_object(settings.get("prompt"))
    return (_json_object(prompt.get("variables")) if prompt is not None else None) or {}


def _prompt_variable_fields(settings: Mapping[str, object]) -> tuple[_PromptVariableField, ...]:
    texts: Final = ((name, _prompt_variable_text(value)) for name, value in _prompt_variables(settings).items())
    return tuple(_PromptVariableField(name=name, text=text) for name, text in texts if text)


def _instruction_fields(settings: Mapping[str, object], *, prompt_variables: bool) -> tuple[_InstructionField, ...]:
    instructions: Final[object] = settings.get("instructions")
    leading: Final = (_InstructionsField(text=instructions),) if isinstance(instructions, str) and instructions else ()
    return (*leading, *_prompt_variable_fields(settings)) if prompt_variables else leading


def _instructions(
    client_event: Mapping[str, object], container: _InstructionsContainer, *, prompt_variables: bool
) -> RealtimeInstructions | None:
    settings: Final = _json_object(client_event.get(container)) or {}
    fields: Final = _instruction_fields(settings, prompt_variables=prompt_variables)
    return RealtimeInstructions(texts=tuple(field.text for field in fields)) if fields else None


def _conversation_item(client_event: Mapping[str, object]) -> RealtimeGuardedItem | None:
    item: Final = _json_object(client_event.get("item"))
    if item is None:
        return None
    if item.get("type") == "function_call_output":
        return _tool_output(client_event, item)
    texts: Final = _typed_texts(item.get("content"))
    role: Final[object] = item.get("role")
    return RealtimeMessageText(role=role if isinstance(role, str) else "user", texts=texts) if any(texts) else None


def realtime_guarded_item(
    client_event: Mapping[str, object],
    forwards_response_instructions: bool = True,
    *,
    forwards_session_instructions: bool = True,
    forwards_prompt_variables: bool = True,
) -> RealtimeGuardedItem | None:
    match client_event.get("type"):
        case "conversation.item.create":
            return _conversation_item(client_event)
        case "session.update" if forwards_session_instructions:
            return _instructions(client_event, "session", prompt_variables=forwards_prompt_variables)
        case "response.create" if forwards_response_instructions:
            return _instructions(client_event, "response", prompt_variables=forwards_prompt_variables)
        case _:
            return None


def rewritten_item(client_event: Mapping[str, object], texts: tuple[str, ...]) -> Mapping[str, object]:
    item: Final = _json_object(client_event.get("item")) or {}
    if item.get("type") == "function_call_output":
        return {**item, "output": " ".join(texts)}
    parts: Final = _content_parts(item.get("content"))
    text_positions: Final = tuple(index for index, part in enumerate(parts) if _typed_text(part) is not None)
    replacements: Final = dict(zip(text_positions, texts))
    merged_away: Final = frozenset(text_positions[len(texts) :])
    return {
        **item,
        "content": [
            _with_text(part, replacements.get(index)) for index, part in enumerate(parts) if index not in merged_away
        ],
    }


def _with_variable_text(value: object, text: str | None) -> object:
    if text is None:
        return value
    return text if isinstance(value, str) else _with_text(value, text)


def _with_masked_variables(settings: Mapping[str, object], masked: Mapping[str, str]) -> Mapping[str, object]:
    if not masked:
        return {}
    variables: Final = _prompt_variables(settings)
    prompt: Final = _json_object(settings.get("prompt")) or {}
    return {
        "prompt": {
            **prompt,
            "variables": {name: _with_variable_text(value, masked.get(name)) for name, value in variables.items()},
        }
    }


def _with_instructions(
    client_event: Mapping[str, object],
    container: _InstructionsContainer,
    texts: tuple[str, ...],
    *,
    prompt_variables: bool,
) -> Mapping[str, object]:
    settings: Final = _json_object(client_event.get(container)) or {}
    screened: Final = tuple(zip(_instruction_fields(settings, prompt_variables=prompt_variables), texts))
    instructions: Final = {"instructions": text for field, text in screened if isinstance(field, _InstructionsField)}
    variables: Final = {field.name: text for field, text in screened if isinstance(field, _PromptVariableField)}
    return {**client_event, container: {**settings, **instructions, **_with_masked_variables(settings, variables)}}


def rewritten_event(
    client_event: Mapping[str, object], texts: tuple[str, ...], *, prompt_variables: bool = True
) -> Mapping[str, object]:
    match client_event.get("type"):
        case "session.update":
            return _with_instructions(client_event, "session", texts, prompt_variables=prompt_variables)
        case "response.create":
            return _with_instructions(client_event, "response", texts, prompt_variables=prompt_variables)
        case _:
            return {**client_event, "item": rewritten_item(client_event, texts)}


def _violation_text(error: Exception) -> str:
    detail: Final[object] = getattr(error, "detail", None)
    detail_object: Final = _json_object(detail)
    if detail_object is not None:
        reason: Final[object] = detail_object.get("error")
        return reason if isinstance(reason, str) and reason else str(error)
    if detail is not None:
        return str(detail)
    return str(error) or _DEFAULT_VIOLATION_MESSAGE


def _is_guardrail_block(error: Exception) -> bool:
    return hasattr(error, "status_code") or isinstance(error, (ValueError, ModifyResponseException))


def _message_content(message: object) -> str | None:
    message_object: Final = _json_object(message)
    content: Final[object] = message_object.get("content") if message_object else None
    return content if isinstance(content, str) else None


def _rewritten_system_messages(screened_object: Mapping[str, object], texts: tuple[str, ...]) -> tuple[str, ...] | None:
    messages: Final = _content_parts(screened_object.get("structured_messages"))
    contents: Final = tuple(_message_content(message) for message in messages)
    rewritten: Final = tuple(content for content in contents if content is not None)
    return rewritten if len(rewritten) == len(contents) == len(texts) and rewritten != texts else None


def _screened_texts(screened: object, texts: tuple[str, ...], *, instructions: bool) -> tuple[str, ...]:
    screened_object: Final = _json_object(screened)
    rewritten_messages: Final = (
        _rewritten_system_messages(screened_object, texts) if screened_object is not None and instructions else None
    )
    if rewritten_messages is not None:
        return rewritten_messages
    try:
        returned: Final = _TEXTS.validate_python(screened_object.get("texts") if screened_object else None)
    except ValidationError:
        return texts
    return returned if len(returned) == len(texts) else texts


def _guardrail_inputs(texts: tuple[str, ...], *, instructions: bool) -> "GenericGuardrailAPIInputs":
    if not instructions:
        return {"texts": list(texts), "images": []}
    return {
        "texts": list(texts),
        "images": [],
        "structured_messages": [{"role": "system", "content": text} for text in texts],
    }


async def _guardrail_outcome(
    guardrail: "CustomGuardrail", texts: tuple[str, ...], request_data: Mapping[str, object], *, instructions: bool
) -> RealtimeGuardrailBlock | tuple[str, ...]:
    try:
        screened: Final = await guardrail.apply_guardrail(
            inputs=_guardrail_inputs(texts, instructions=instructions),
            request_data=dict(request_data),
            input_type="request",
        )
    except Exception as error:
        if not _is_guardrail_block(error):
            verbose_logger.exception("[realtime guardrail] unexpected error in apply_guardrail: %s", error)
            raise
        return RealtimeGuardrailBlock(
            message=guardrail.realtime_violation_message or _violation_text(error),
            ends_session_on_violation=guardrail.on_violation == "end_session",
            end_session_after_n_fails=guardrail.end_session_after_n_fails,
        )
    return _screened_texts(screened, texts, instructions=instructions)


async def _screen(
    guardrails: Sequence["CustomGuardrail"],
    texts: tuple[str, ...],
    request_data: Mapping[str, object],
    *,
    instructions: bool,
) -> RealtimeGuardrailBlock | tuple[str, ...]:
    if not guardrails:
        return texts
    outcome: Final = await _guardrail_outcome(guardrails[0], texts, request_data, instructions=instructions)
    if isinstance(outcome, RealtimeGuardrailBlock):
        return outcome
    return await _screen(guardrails[1:], outcome, request_data, instructions=instructions)


async def _screened_until_block(
    guardrails: Sequence["CustomGuardrail"],
    texts: tuple[str, ...],
    request_data: Mapping[str, object],
    *,
    instructions: bool,
) -> AsyncIterator[RealtimeGuardrailBlock | str]:
    for text in texts:
        if isinstance(
            outcome := await _screen(guardrails, (text,), request_data, instructions=instructions),
            RealtimeGuardrailBlock,
        ):
            yield outcome
            return
        for screened in outcome:
            yield screened


def _block_or_texts(outcomes: Sequence[RealtimeGuardrailBlock | str]) -> RealtimeGuardrailBlock | tuple[str, ...]:
    block: Final = next((outcome for outcome in outcomes if isinstance(outcome, RealtimeGuardrailBlock)), None)
    return block if block is not None else tuple(outcome for outcome in outcomes if isinstance(outcome, str))


async def _screen_each(
    guardrails: Sequence["CustomGuardrail"],
    texts: tuple[str, ...],
    request_data: Mapping[str, object],
    *,
    instructions: bool,
) -> RealtimeGuardrailBlock | tuple[str, ...]:
    screened: Final = _screened_until_block(guardrails, texts, request_data, instructions=instructions)
    return _block_or_texts([outcome async for outcome in screened])


def _joins(texts: tuple[str, ...]) -> tuple[str, ...]:
    unspaced: Final = "".join(texts)
    boundaries: Final = zip(texts, texts[1:])
    word_break_unknown: Final = any(not left[-1:].isspace() and not right[:1].isspace() for left, right in boundaries)
    return (unspaced, " ".join(texts)) if word_break_unknown else (unspaced,)


async def _rewritten_parts(
    guardrails: Sequence["CustomGuardrail"],
    texts: tuple[str, ...],
    request_data: Mapping[str, object],
    *,
    instructions: bool,
) -> RealtimeGuardrailBlock | tuple[str, ...]:
    parts: Final = await _screen_each(guardrails, texts, request_data, instructions=instructions)
    if isinstance(parts, RealtimeGuardrailBlock):
        return parts
    rejoined: Final = _joins(parts)
    screened_rejoined: Final = await _screen_each(guardrails, rejoined, request_data, instructions=instructions)
    if isinstance(screened_rejoined, RealtimeGuardrailBlock):
        return screened_rejoined
    masked_join: Final = next((text for text, join in zip(screened_rejoined, rejoined) if text != join), None)
    return parts if masked_join is None else (masked_join,)


def _in_role_scope(guardrail: "CustomGuardrail", role: str) -> bool:
    from litellm.llms.base_llm.guardrail_translation.utils import (
        effective_scan_only_tool_results_for_guardrail,
        effective_skip_system_message_for_guardrail,
        effective_skip_tool_message_for_guardrail,
        role_out_of_guardrail_scope,
    )

    return not role_out_of_guardrail_scope(
        role,
        skip_system_message=effective_skip_system_message_for_guardrail(guardrail),
        skip_tool_message=effective_skip_tool_message_for_guardrail(guardrail),
        scan_only_tool_results=effective_scan_only_tool_results_for_guardrail(guardrail),
    )


@dataclass(slots=True)
class RealtimeGuardrailPicks:
    by_check: dict[tuple[frozenset[str], str], GuardrailPicks] = field(  # mutable-ok: one pick set per check and role
        default_factory=dict
    )

    def for_check(self, event_hooks: Iterable[str], role: str) -> GuardrailPicks:
        return self.by_check.setdefault((frozenset(event_hooks), role), GuardrailPicks())


def realtime_session_callbacks(
    callbacks: Iterable[object],
    request_data: Mapping[str, object],
    event_hooks: Sequence["GuardrailEventHooks"],
    role: str,
    picks: RealtimeGuardrailPicks,
) -> tuple[object, ...]:
    check_data: Final = {**request_data, "stream": True}

    def screens(callback: "CustomGuardrail") -> bool:
        guardrail: Final = realtime_runner_guardrail(callback, check_data, event_hooks)
        return guardrail is not None and _in_role_scope(guardrail, role)

    return proxy_load_balanced_callbacks(callbacks, screens, picks.for_check(event_hooks, role))


def realtime_runner_guardrail(
    callback: object,
    check_data: Mapping[str, object],
    event_hooks: Sequence["GuardrailEventHooks"],
) -> "CustomGuardrail | None":
    from litellm.integrations.custom_guardrail import CustomGuardrail

    if not isinstance(callback, CustomGuardrail) or callback.use_native_lifecycle_hooks:
        return None
    runs: Final = any(
        callback.should_run_guardrail(data=check_data, event_type=event_hook) for event_hook in event_hooks
    )
    return callback if runs else None


def realtime_screening_guardrails(
    role: str,
    event_hooks: Sequence["GuardrailEventHooks"],
    check_data: Mapping[str, object],
    callbacks: Iterable[object],
) -> tuple["CustomGuardrail", ...]:
    runner_guardrails: Final = (realtime_runner_guardrail(callback, check_data, event_hooks) for callback in callbacks)
    guardrails: Final = {
        id(guardrail): guardrail
        for guardrail in runner_guardrails
        if guardrail is not None and _in_role_scope(guardrail, role)
    }
    return tuple(guardrails.values())


async def realtime_guardrail_verdict(
    texts: tuple[str, ...],
    role: str,
    event_hooks: Sequence["GuardrailEventHooks"],
    request_data: Mapping[str, object],
    user_api_key_dict: object | None,
    callbacks: Iterable[object],
) -> RealtimeGuardrailVerdict:
    return await _texts_verdict(
        texts, role, event_hooks, request_data, user_api_key_dict, callbacks, instructions=False
    )


async def _texts_verdict(
    texts: tuple[str, ...],
    role: str,
    event_hooks: Sequence["GuardrailEventHooks"],
    request_data: Mapping[str, object],
    user_api_key_dict: object | None,
    callbacks: Iterable[object],
    *,
    instructions: bool,
) -> RealtimeGuardrailVerdict:
    check_data: Final = {**request_data, "transcript": " ".join(texts), "stream": True}
    in_scope: Final = realtime_screening_guardrails(role, event_hooks, check_data, callbacks)
    guardrail_request_data: Final = {
        **{key: _turn_copy(value) for key, value in request_data.items()},
        "user_api_key_dict": user_api_key_dict,
    }
    joined: Final = _joins(texts)
    screened: Final = await _screen_each(in_scope, joined, guardrail_request_data, instructions=instructions)
    if isinstance(screened, RealtimeGuardrailBlock):
        return screened
    if screened == joined:
        return None
    rewritten: Final = (
        screened
        if len(texts) < 2
        else await _rewritten_parts(in_scope, texts, guardrail_request_data, instructions=instructions)
    )
    if isinstance(rewritten, RealtimeGuardrailBlock):
        return rewritten
    return None if rewritten == texts else RealtimeGuardrailRewrite(texts=rewritten)


async def _separately_screened(
    texts: tuple[str, ...],
    event_hooks: Sequence["GuardrailEventHooks"],
    request_data: Mapping[str, object],
    user_api_key_dict: object | None,
    callbacks: tuple[object, ...],
) -> AsyncIterator[RealtimeGuardrailBlock | str]:
    for text in texts:
        match await _texts_verdict(
            (text,), "system", event_hooks, request_data, user_api_key_dict, callbacks, instructions=True
        ):
            case RealtimeGuardrailBlock() as block:
                yield block
                return
            case RealtimeGuardrailRewrite(texts=masked):
                yield " ".join(masked)
            case None:
                yield text


async def realtime_instructions_verdict(
    texts: tuple[str, ...],
    event_hooks: Sequence["GuardrailEventHooks"],
    request_data: Mapping[str, object],
    user_api_key_dict: object | None,
    callbacks: Iterable[object],
) -> RealtimeGuardrailVerdict:
    outcomes: Final = [
        outcome
        async for outcome in _separately_screened(texts, event_hooks, request_data, user_api_key_dict, tuple(callbacks))
    ]
    screened: Final = _block_or_texts(outcomes)
    if isinstance(screened, RealtimeGuardrailBlock):
        return screened
    return None if screened == texts else RealtimeGuardrailRewrite(texts=screened)


async def realtime_verdict_or_unavailable(
    pending: Awaitable[RealtimeGuardrailVerdict],
) -> RealtimeGuardrailVerdict | RealtimeGuardrailUnavailable:
    try:
        return await pending
    except Exception as error:  # noqa: BLE001  # a guardrail that cannot decide fails closed, never as a relay failure
        verbose_logger.warning("[realtime guardrail] a guardrail could not decide, ending the session: %s", error)
        return RealtimeGuardrailUnavailable()


def guardrail_violation_error_event(message: str) -> str:
    return json.dumps(
        {
            "type": "error",
            "error": {"type": "guardrail_violation", "message": message, "code": "content_policy_violation"},
        }
    )


def guardrail_voice_prompt_events(message: str) -> tuple[str, str]:
    prompt: Final = f"Say exactly the following message to the user, word for word, do not add anything else: {message}"
    return (
        json.dumps(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]},
            }
        ),
        json.dumps({"type": "response.create"}),
    )
