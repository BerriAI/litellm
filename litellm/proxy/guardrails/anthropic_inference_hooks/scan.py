import asyncio
import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, product
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast  # noqa: TID251  # the translation is typed for CustomGuardrail only

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import CustomGuardrail, guardrail_log_entries
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite, unappliable_request_rewrite
from litellm.proxy.guardrails.anthropic_inference_hooks.transcript import TranscriptFrame, anthropic_request
from litellm.proxy.guardrails.auto_router_compression import is_compression_guardrail
from litellm.proxy.guardrails.exception_utils import is_content_block
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.anthropic_inference_hooks import AnthropicInferenceHooksSettings
from litellm.types.utils import GenericGuardrailAPIInputs, StandardLoggingGuardrailInformation

_PROMPT_STAGES: Final = (GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call)
_REPLACEABLE_FIELDS: Final = ("texts", "tool_calls", "structured_messages")
_CLOSED_SWITCHES: Final[Mapping[str, object]] = MappingProxyType(
    {"unreachable_fallback": "fail_closed", "fail_on_error": True, "block_on_error": True}
)


@dataclass(frozen=True, slots=True)
class Passed:
    guardrail: str


@dataclass(frozen=True, slots=True)
class Blocked:
    guardrail: str


@dataclass(frozen=True, slots=True)
class Redacted:
    guardrail: str
    kinds: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Failed:
    guardrail: str
    reason: str


Outcome: TypeAlias = Passed | Blocked | Redacted | Failed


@dataclass(frozen=True, slots=True)
class GuardrailRun:
    outcome: Outcome
    log_entries: tuple[StandardLoggingGuardrailInformation, ...] = ()
    was_asked: bool = False


@dataclass(frozen=True, slots=True)
class UnknownGuardrail:
    name: str


@dataclass(frozen=True, slots=True)
class UncallableGuardrail:
    name: str
    class_name: str


@dataclass(frozen=True, slots=True)
class UndecidedGuardrail:
    """A ``default_on`` guardrail that raised when asked whether it runs on prompts, so it cannot be left out."""

    name: str
    reason: str


GuardrailProblem: TypeAlias = UnknownGuardrail | UncallableGuardrail | UndecidedGuardrail


def active_guardrails() -> tuple[CustomGuardrail, ...]:
    loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(callback_type=CustomGuardrail)
    return tuple(logger for logger in loggers if isinstance(logger, CustomGuardrail))


def _runs_on_every_prompt(guardrail: CustomGuardrail) -> bool:
    return guardrail.default_on is True and any(
        guardrail.should_run_guardrail(data={"metadata": {}, "stream": stream}, event_type=stage) is True
        for stage, stream in product(_PROMPT_STAGES, (True, False))
    )


def _run_by_default(guardrail: CustomGuardrail) -> CustomGuardrail | UndecidedGuardrail | None:
    try:
        return guardrail if _runs_on_every_prompt(guardrail) else None
    except Exception as error:  # noqa: BLE001  # guardrail code raises anything, an unlicensed tag mode for one
        return UndecidedGuardrail(_name(guardrail), str(error))


def _named(name: str, active: Sequence[CustomGuardrail]) -> CustomGuardrail | UnknownGuardrail:
    return next((guardrail for guardrail in active if guardrail.guardrail_name == name), UnknownGuardrail(name))


def _name(guardrail: CustomGuardrail) -> str:
    return guardrail.guardrail_name or type(guardrail).__name__


def select_guardrails(
    settings: AnthropicInferenceHooksSettings, active: Sequence[CustomGuardrail]
) -> tuple[CustomGuardrail | GuardrailProblem, ...]:
    """The guardrails a frame is checked by, with a problem in the place of each one that cannot check it."""
    listed: Final = tuple(_named(name, active) for name in dict.fromkeys(settings.guardrails))
    not_listed: Final = tuple(guardrail for guardrail in active if not any(guardrail is other for other in listed))
    default_on: Final = tuple(
        _run_by_default(guardrail) for guardrail in not_listed if not is_compression_guardrail(guardrail)
    )
    return tuple(
        UncallableGuardrail(_name(chosen), type(chosen).__name__)
        if isinstance(chosen, CustomGuardrail) and not chosen.uses_apply_guardrail_interface()
        else chosen
        for chosen in (*listed, *default_on)
        if chosen is not None and not is_compression_guardrail(chosen)
    )


def _failing_closed(guardrail: CustomGuardrail) -> CustomGuardrail:
    """``guardrail``, raising when its service is down even where the gateway's own traffic is let through."""
    left_open: Final = tuple(
        switch for switch, closed in _CLOSED_SWITCHES.items() if getattr(guardrail, switch, closed) != closed
    )
    if not left_open:
        return guardrail
    closing: Final = copy.copy(guardrail)
    for switch in left_open:
        setattr(closing, switch, _CLOSED_SWITCHES[switch])
    return closing


class _AskedGuardrail:
    """``guardrail`` as the Messages translation calls it, with the reply normalized for the translation.

    An emptied field, or another number of tool calls, reads as nothing to change there, so it is raised as the rewrite
    it asks for. The translation detects edits by list identity. Preserve it for equal copies and change it for
    in-place edits.
    """

    def __init__(self, guardrail: CustomGuardrail) -> None:
        self._guardrail: Final = guardrail
        self.was_asked: bool = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._guardrail, name)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail.apply_guardrail contract
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.was_asked = True
        given: Final = tuple(field for field in _REPLACEABLE_FIELDS if inputs.get(field))
        calls_given: Final = len(inputs.get("tool_calls") or ())
        messages: Final = inputs.get("structured_messages")
        messages_before: Final = copy.deepcopy(messages)
        returned: Final = await _failing_closed(self._guardrail).apply_guardrail(
            inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
        )
        if any(returned.get(field) is not None and not returned.get(field) for field in given):
            raise unappliable_request_rewrite(self._guardrail.guardrail_name)
        calls: Final = returned.get("tool_calls")
        if calls_given and calls is not None and len(calls) != calls_given:
            raise unappliable_request_rewrite(self._guardrail.guardrail_name)
        updated: Final = returned.get("structured_messages")
        if messages is not None and updated is messages and updated != messages_before:
            return {**returned, "structured_messages": list(messages)}
        if messages is not None and updated == messages_before:
            return {**returned, "structured_messages": messages}
        return returned


def _masked_kinds(entry: StandardLoggingGuardrailInformation) -> Iterable[str]:
    return (entry["masked_entity_count"] or ()) if "masked_entity_count" in entry else ()


def _redacted_kinds(entries: Sequence[StandardLoggingGuardrailInformation]) -> tuple[str, ...]:
    return tuple(sorted(frozenset(chain.from_iterable(map(_masked_kinds, entries)))))


def _applied_outcome(name: str, request_data: Mapping[str, object], *, rewritten: bool) -> Outcome:
    if _failed_to_respond(request_data):
        return Failed(name, "guardrail_failed_to_respond")
    if rewritten:
        return Redacted(name, _redacted_kinds(guardrail_log_entries(request_data)))
    return Passed(name)


async def _outcome(
    guardrail: _AskedGuardrail,
    name: str,
    frame: TranscriptFrame,
    request_data: dict[str, object],  # mutable-ok: the guardrail rewrites it and records its verdict on it
) -> Outcome:
    try:
        await AnthropicMessagesHandler().process_input_messages(  # pyright: ignore[reportUnknownMemberType]  # takes a bare dict
            data=request_data,
            guardrail_to_apply=cast("CustomGuardrail", guardrail),  # cast-ok: it forwards every attribute to one
        )
        rewritten: Final = request_data["messages"] != anthropic_request(frame)["messages"]
        return _applied_outcome(name, request_data, rewritten=rewritten)
    except UnappliableRequestRewrite:
        return _applied_outcome(name, request_data, rewritten=True)
    except Exception as error:  # noqa: BLE001  # guardrail code raises anything, and what it raised decides the outcome
        return Blocked(name) if is_content_block(error) else Failed(name, type(error).__name__)


def _failed_to_respond(request_data: Mapping[str, object]) -> bool:
    return any(
        "guardrail_status" in entry and entry["guardrail_status"] == "guardrail_failed_to_respond"
        for entry in guardrail_log_entries(request_data)
    )


def _gateway_request(frame: TranscriptFrame) -> dict[str, object]:  # mutable-ok: guardrails take the request as a dict
    """The frame as guardrails find a ``/v1/messages`` request on the gateway, without the caller's headers."""
    return {
        **anthropic_request(frame),
        "metadata": {},
        "proxy_server_request": {
            "url": "/v1/messages",
            "method": "POST",
            "headers": {},
            "body": anthropic_request(frame),
        },
    }


async def _run(guardrail: CustomGuardrail | GuardrailProblem, frame: TranscriptFrame) -> GuardrailRun:
    match guardrail:
        case UnknownGuardrail(name=name):
            return GuardrailRun(Failed(name, "not loaded"))
        case UncallableGuardrail(name=name):
            return GuardrailRun(Failed(name, "cannot be called directly"))
        case UndecidedGuardrail(name=name, reason=reason):
            return GuardrailRun(Failed(name, reason))
        case CustomGuardrail():
            asked: Final = _AskedGuardrail(guardrail)
            request_data: Final = _gateway_request(frame)
            outcome: Final = await _outcome(asked, _name(guardrail), frame, request_data)
            if isinstance(outcome, Failed):
                verbose_proxy_logger.error(
                    "Anthropic Inference hooks: guardrail '%s' failed to check a frame: %s",
                    outcome.guardrail,
                    outcome.reason,
                )
            return GuardrailRun(outcome, guardrail_log_entries(request_data), was_asked=asked.was_asked)


async def scan_frame(
    guardrails: Sequence[CustomGuardrail | GuardrailProblem], frame: TranscriptFrame
) -> tuple[GuardrailRun, ...]:
    """Check the frame's original transcript with every guardrail, so none sees what another one rewrote."""
    return tuple(await asyncio.gather(*(_run(guardrail, frame) for guardrail in guardrails)))
