import asyncio
import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import ClassVar, Final, Literal, TypeAlias

from typing_extensions import override

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import CustomGuardrail, guardrail_log_entries
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.proxy.guardrails.anthropic_inference_hooks.transcript import TranscriptFrame, anthropic_request
from litellm.proxy.guardrails.auto_router_compression import is_compression_guardrail
from litellm.proxy.guardrails.exception_utils import is_content_block
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.anthropic_inference_hooks import AnthropicInferenceHooksSettings
from litellm.types.utils import GenericGuardrailAPIInputs, StandardLoggingGuardrailInformation

_PROMPT_STAGES: Final = (GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call)
_CONTENT_FIELDS: Final = ("texts", "images", "tool_calls", "tools", "structured_messages")
_SCOPE_FIELDS: Final = ("skip_tool_message_in_guardrail", "scan_only_tool_results", "scan_tool_calls_as_text")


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


@dataclass(frozen=True, slots=True)
class UnknownGuardrail:
    name: str


@dataclass(frozen=True, slots=True)
class UncallableGuardrail:
    name: str
    class_name: str


GuardrailProblem: TypeAlias = UnknownGuardrail | UncallableGuardrail


def active_guardrails() -> tuple[CustomGuardrail, ...]:
    loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(callback_type=CustomGuardrail)
    return tuple(logger for logger in loggers if isinstance(logger, CustomGuardrail))


def _runs_on_every_prompt(guardrail: CustomGuardrail) -> bool:
    return (
        guardrail.default_on is True
        and guardrail.team_scope_allows({})
        and guardrail.runs_on_mcp_events(_PROMPT_STAGES)
    )


def _named(name: str, active: Sequence[CustomGuardrail]) -> CustomGuardrail | UnknownGuardrail:
    return next((guardrail for guardrail in active if guardrail.guardrail_name == name), UnknownGuardrail(name))


def _name(guardrail: CustomGuardrail) -> str:
    return guardrail.guardrail_name or type(guardrail).__name__


def select_guardrails(
    settings: AnthropicInferenceHooksSettings, active: Sequence[CustomGuardrail]
) -> tuple[CustomGuardrail | GuardrailProblem, ...]:
    """The guardrails a frame is checked by, with a problem in the place of each one that cannot check it."""
    listed: Final = tuple(_named(name, active) for name in dict.fromkeys(settings.guardrails))
    default_on: Final = tuple(
        guardrail
        for guardrail in active
        if not any(guardrail is other for other in listed) and _runs_on_every_prompt(guardrail)
    )
    return tuple(
        guardrail
        if isinstance(guardrail, UnknownGuardrail) or guardrail.uses_apply_guardrail_interface()
        else UncallableGuardrail(_name(guardrail), type(guardrail).__name__)
        for guardrail in (*listed, *default_on)
        if not is_compression_guardrail(guardrail)
    )


class _InputsReader(CustomGuardrail):
    """Keeps the inputs the Anthropic Messages translation hands to ``guardrail``, without checking them."""

    records_own_guardrail_information: ClassVar[bool] = True

    def __init__(self, guardrail: CustomGuardrail) -> None:
        super().__init__(guardrail_name=guardrail.guardrail_name)  # pyright: ignore[reportUnknownMemberType]  # untyped kwargs
        for field in _SCOPE_FIELDS:
            setattr(self, field, getattr(guardrail, field, None))
        self.inputs: GenericGuardrailAPIInputs | None = None

    @override
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail.apply_guardrail contract
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.inputs = inputs
        return inputs


def _failing_closed(guardrail: CustomGuardrail) -> CustomGuardrail:
    """``guardrail``, raising when its service is down even where the gateway's own traffic is let through."""
    if getattr(guardrail, "unreachable_fallback", None) != "fail_open":
        return guardrail
    closed: Final = copy.copy(guardrail)
    setattr(closed, "unreachable_fallback", "fail_closed")  # noqa: B010  # declared by each guardrail class that has it
    return closed


def _was_redacted(inputs: Mapping[str, object], returned: Mapping[str, object]) -> bool:
    return any(returned.get(field) and returned.get(field) != inputs.get(field) for field in _CONTENT_FIELDS)


def _masked_kinds(entry: StandardLoggingGuardrailInformation) -> Iterable[str]:
    return (entry["masked_entity_count"] or ()) if "masked_entity_count" in entry else ()


def _redacted_kinds(entries: Sequence[StandardLoggingGuardrailInformation]) -> tuple[str, ...]:
    return tuple(sorted(frozenset(chain.from_iterable(map(_masked_kinds, entries)))))


async def _outcome(
    guardrail: CustomGuardrail,
    inputs: GenericGuardrailAPIInputs,
    request_data: dict[str, object],  # mutable-ok: the guardrail records its verdict on the request dict
) -> Outcome:
    name: Final = _name(guardrail)
    try:
        returned: Final = await _failing_closed(guardrail).apply_guardrail(
            inputs=copy.deepcopy(inputs), request_data=request_data, input_type="request"
        )
    except Exception as error:  # noqa: BLE001  # guardrail code raises anything, and what it raised decides the outcome
        if _failed_to_respond(request_data) or not is_content_block(error):
            return Failed(name, type(error).__name__)
        return Blocked(name)
    if _failed_to_respond(request_data):
        return Failed(name, "guardrail_failed_to_respond")
    if _was_redacted(inputs, returned):
        return Redacted(name, _redacted_kinds(guardrail_log_entries(request_data)))
    return Passed(name)


def _failed_to_respond(request_data: Mapping[str, object]) -> bool:
    return any(
        "guardrail_status" in entry and entry["guardrail_status"] == "guardrail_failed_to_respond"
        for entry in guardrail_log_entries(request_data)
    )


async def _run(guardrail: CustomGuardrail | GuardrailProblem, frame: TranscriptFrame) -> GuardrailRun:
    match guardrail:
        case UnknownGuardrail(name=name):
            return GuardrailRun(Failed(name, "not loaded"))
        case UncallableGuardrail(name=name):
            return GuardrailRun(Failed(name, "cannot be called directly"))
        case CustomGuardrail():
            reader: Final = _InputsReader(guardrail)
            await AnthropicMessagesHandler().process_input_messages(  # pyright: ignore[reportUnknownMemberType]  # takes a bare dict
                data=anthropic_request(frame), guardrail_to_apply=reader
            )
            if reader.inputs is None:
                return GuardrailRun(Passed(_name(guardrail)))
            request_data: Final = {**anthropic_request(frame), "metadata": dict[str, object]()}
            outcome: Final = await _outcome(guardrail, reader.inputs, request_data)
            if isinstance(outcome, Failed):
                verbose_proxy_logger.error(
                    "Anthropic Inference hooks: guardrail '%s' failed to check a frame: %s",
                    outcome.guardrail,
                    outcome.reason,
                )
            return GuardrailRun(outcome, guardrail_log_entries(request_data))


async def scan_frame(
    guardrails: Sequence[CustomGuardrail | GuardrailProblem], frame: TranscriptFrame
) -> tuple[GuardrailRun, ...]:
    """Check the frame's original transcript with every guardrail, so none sees what another one rewrote."""
    return tuple(await asyncio.gather(*(_run(guardrail, frame) for guardrail in guardrails)))
