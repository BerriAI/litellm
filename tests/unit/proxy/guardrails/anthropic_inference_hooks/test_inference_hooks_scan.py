import asyncio
import copy
import json
from collections.abc import Callable
from typing import Final, Literal

import httpx
import pytest
from fastapi import HTTPException
from pydantic import JsonValue

from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException, ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.anthropic_inference_hooks.scan import (
    Blocked,
    Failed,
    Outcome,
    Passed,
    Redacted,
    UncallableGuardrail,
    UnknownGuardrail,
    scan_frame,
    select_guardrails,
)
from litellm.proxy.guardrails.anthropic_inference_hooks.transcript import TranscriptFrame, parse_frame
from litellm.proxy.guardrails.guardrail_hooks.headroom.headroom import HeadroomGuardrail
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.proxy.guardrails.anthropic_inference_hooks import AnthropicInferenceHooksSettings
from litellm.types.utils import GenericGuardrailAPIInputs

_Check = Callable[["_Guardrail", GenericGuardrailAPIInputs, dict[str, object]], GenericGuardrailAPIInputs]


class _Guardrail(CustomGuardrail):
    def __init__(
        self,
        name: str,
        check: _Check = lambda _guardrail, inputs, _data: inputs,
        *,
        mode: GuardrailEventHooks = GuardrailEventHooks.pre_call,
        default_on: bool = True,
    ) -> None:
        super().__init__(guardrail_name=name, event_hook=mode, default_on=default_on)
        self.check: Final = check
        self.unreachable_fallback = "fail_closed"

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        return self.check(self, inputs, request_data)


class _HooksOnlyGuardrail(CustomGuardrail):
    """A guardrail written against the LLM call hooks, with no apply_guardrail."""


def _settings(*listed: str) -> AnthropicInferenceHooksSettings:
    return AnthropicInferenceHooksSettings(signing_secret="whsec_c3ludGhldGljLWtleS0x", guardrails=listed)


def _frame(*blocks: JsonValue, frame_type: str = "prompt") -> TranscriptFrame:
    message: Final = {"role": "user", "content": list(blocks)}
    frame: Final = parse_frame(json.dumps({"type": frame_type, "messages": [message]}).encode())
    assert isinstance(frame, TranscriptFrame)
    return frame


def _outcomes(*guardrails: CustomGuardrail, frame: TranscriptFrame | None = None) -> tuple[Outcome, ...]:
    scanned: Final = frame or _frame({"type": "text", "text": "call Ana"})
    return tuple(run.outcome for run in asyncio.run(scan_frame(guardrails, scanned)))


def _raising(error: Exception) -> _Check:
    def check(
        _guardrail: _Guardrail, _inputs: GenericGuardrailAPIInputs, _data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        raise error

    return check


def _masking(
    guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, data: dict[str, object]
) -> GenericGuardrailAPIInputs:
    guardrail.add_standard_logging_guardrail_information_to_request_data(
        guardrail_json_response="mask",
        request_data=data,
        guardrail_status="success",
        masked_entity_count={"PERSON": 1},
    )
    inputs["texts"] = [text.replace("Ana", "[PERSON]") for text in inputs["texts"]]
    return inputs


def _blocking_on_ana(
    _guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, _data: dict[str, object]
) -> GenericGuardrailAPIInputs:
    if any("Ana" in text for text in inputs["texts"]):
        raise HTTPException(status_code=400, detail="blocked")
    return inputs


def _failing_silently(
    guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, data: dict[str, object]
) -> GenericGuardrailAPIInputs:
    guardrail.add_standard_logging_guardrail_information_to_request_data(
        guardrail_json_response={}, request_data=data, guardrail_status="guardrail_failed_to_respond"
    )
    return inputs


def _raising_after_logging_a_failure(error: Exception) -> _Check:
    def check(
        guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        _failing_silently(guardrail, inputs, data)
        raise error

    return check


def _returning(change: Callable[[GenericGuardrailAPIInputs], object]) -> _Check:
    def check(
        _guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, _data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        return change(inputs)  # pyright: ignore[reportReturnType]  # guardrail code can return anything

    return check


def _following_its_fallback(
    guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, _data: dict[str, object]
) -> GenericGuardrailAPIInputs:
    if guardrail.unreachable_fallback == "fail_open":
        return inputs
    raise httpx.ConnectError("scanner is down")


def _caused_by_an_outage() -> HTTPException:
    error: Final = HTTPException(status_code=400, detail="scanner is down")
    error.__cause__ = httpx.ConnectError("refused")
    return error


def test_default_on_guardrails_for_prompts_run_and_listed_ones_run_whatever_their_mode() -> None:
    before, during, after, listed, idle = (
        _Guardrail("before"),
        _Guardrail("during", mode=GuardrailEventHooks.during_call),
        _Guardrail("after", mode=GuardrailEventHooks.post_call),
        _Guardrail("listed", mode=GuardrailEventHooks.post_call, default_on=False),
        _Guardrail("idle", default_on=False),
    )
    active: Final = (before, during, after, listed, idle)
    assert select_guardrails(_settings(), active) == (before, during)
    assert select_guardrails(_settings("listed"), active) == (listed, before, during)


def test_a_listed_guardrail_that_is_also_default_on_runs_once() -> None:
    guardrail: Final = _Guardrail("both")
    assert select_guardrails(_settings("both", "both"), (guardrail,)) == (guardrail,)


def test_a_guardrail_of_one_team_does_not_run() -> None:
    of_a_team: Final = _Guardrail("team")
    of_a_team.team_id = "team-1"
    assert select_guardrails(_settings(), (of_a_team,)) == ()


@pytest.mark.parametrize(
    ("mode", "runs"),
    [
        (Mode(tags={"finance": "pre_call"}), False),
        (Mode(tags={"finance": "pre_call"}, default="post_call"), False),
        (Mode(tags={"finance": "post_call"}, default="pre_call"), True),
        (Mode(tags={"finance": "post_call"}, default=["during_call", "post_call"]), True),
    ],
)
def test_a_tag_scoped_guardrail_runs_only_when_its_default_mode_checks_prompts(
    monkeypatch: pytest.MonkeyPatch, mode: Mode, runs: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    guardrail: Final = _Guardrail("tagged")
    guardrail.event_hook = mode
    assert select_guardrails(_settings(), (guardrail,)) == ((guardrail,) if runs else ())


@pytest.mark.parametrize("scope", ["streaming", "non_streaming"])
def test_a_guardrail_for_one_kind_of_stream_runs(scope: str) -> None:
    guardrail: Final = _Guardrail("scoped")
    guardrail.apply_stream_scope(scope)
    assert select_guardrails(_settings(), (guardrail,)) == (guardrail,)


@pytest.mark.parametrize("listed", [(), ("squeeze",)])
def test_a_compression_guardrail_never_runs(listed: tuple[str, ...]) -> None:
    compressor: Final = HeadroomGuardrail(
        api_base="http://compressor.invalid",
        guardrail_name="squeeze",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    assert select_guardrails(_settings(*listed), (compressor,)) == ()


def test_a_guardrail_that_cannot_check_a_frame_is_reported_and_fails_the_scan() -> None:
    hooks_only: Final = _HooksOnlyGuardrail(
        guardrail_name="hooks-only", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    selected: Final = select_guardrails(_settings("missing"), (hooks_only,))
    assert selected == (UnknownGuardrail("missing"), UncallableGuardrail("hooks-only", "_HooksOnlyGuardrail"))
    runs: Final = asyncio.run(scan_frame(selected, _frame({"type": "text", "text": "hi"})))
    assert [(type(run.outcome), run.outcome.guardrail) for run in runs] == [(Failed, "missing"), (Failed, "hooks-only")]


def test_every_guardrail_checks_the_original_text() -> None:
    assert _outcomes(_Guardrail("masker", _masking), _Guardrail("blocker", _blocking_on_ana)) == (
        Redacted("masker", ("PERSON",)),
        Blocked("blocker"),
    )


@pytest.mark.parametrize(
    "error",
    [
        HTTPException(status_code=400, detail="blocked"),
        GuardrailRaisedException(guardrail_name="g", message="blocked", blocked_content=True),
    ],
)
def test_a_policy_block_is_a_block(error: Exception) -> None:
    assert _outcomes(_Guardrail("g", _raising(error))) == (Blocked("g"),)


@pytest.mark.parametrize(
    "check",
    [
        _raising(httpx.ReadTimeout("slow")),
        _raising(HTTPException(status_code=429, detail="rate limited")),
        _raising(GuardrailRaisedException(guardrail_name="g", message="unreachable")),
        _raising(_caused_by_an_outage()),
        _failing_silently,
    ],
)
def test_a_guardrail_that_did_not_reach_a_verdict_is_a_failure(check: _Check) -> None:
    (outcome,) = _outcomes(_Guardrail("g", check))
    assert isinstance(outcome, Failed) and outcome.guardrail == "g", outcome


def test_a_guardrail_set_to_fail_open_still_fails_here_and_keeps_its_own_setting() -> None:
    guardrail: Final = _Guardrail("g", _following_its_fallback)
    guardrail.unreachable_fallback = "fail_open"
    (outcome,) = _outcomes(guardrail)
    assert isinstance(outcome, Failed), outcome
    assert guardrail.unreachable_fallback == "fail_open"


@pytest.mark.parametrize(
    "error",
    [
        BlockedPiiEntityError(entity_type="CREDIT_CARD", guardrail_name="g"),
        ModifyResponseException(message="refused", model="m", request_data={}, guardrail_name="g"),
        HTTPException(status_code=400, detail="blocked"),
    ],
)
def test_a_block_is_a_block_even_when_the_guardrail_logged_it_as_a_failure(error: Exception) -> None:
    assert _outcomes(_Guardrail("g", _raising_after_logging_a_failure(error))) == (Blocked("g"),)


_RICH_FRAME: Final = _frame(
    {"type": "text", "text": "call Ana"},
    {"type": "attachment", "file_name": "a.txt", "text": "about Bo"},
    {"type": "tool_use", "id": "toolu_1", "tool_name": "mail", "input": {"to": ["Ana", 1, None], "draft": True}},
    {"type": "tool_result", "content": "sent to Ana", "is_error": True, "tool_use_id": "toolu_1"},
    {"type": "tool_result", "content": "", "is_error": False, "tool_use_id": None},
)


@pytest.mark.parametrize(
    "change",
    [
        lambda inputs: GenericGuardrailAPIInputs(texts=list(inputs["texts"]), images=[]),
        lambda inputs: copy.deepcopy(inputs),
        lambda inputs: {**inputs, "tools": [], "vendor_verdict": "clean", "stream_holdback_chars": 3},
        lambda _inputs: {},
    ],
    ids=["rebuilt_texts", "equal_copy", "unrelated_fields", "nothing_to_replace"],
)
def test_a_guardrail_that_changed_no_content_did_not_redact(
    change: Callable[[GenericGuardrailAPIInputs], object],
) -> None:
    assert _outcomes(_Guardrail("g", _returning(change)), frame=_RICH_FRAME) == (Passed("g"),)


@pytest.mark.parametrize("field", ["texts", "tool_calls", "structured_messages"])
def test_a_guardrail_that_empties_what_it_was_given_wanted_to_redact(field: str) -> None:
    emptied: Final = _Guardrail("g", _returning(lambda inputs: {**inputs, field: []}))
    assert _outcomes(emptied, frame=_RICH_FRAME) == (Redacted("g", ()),)


def test_a_guardrail_that_replaces_every_text_with_one_message_wanted_to_redact() -> None:
    replaced: Final = _Guardrail("g", _returning(lambda inputs: {**inputs, "texts": ["not allowed"]}))
    assert _outcomes(replaced, frame=_RICH_FRAME) == (Redacted("g", ()),)


@pytest.mark.parametrize("reply", [None, "allow", 7])
def test_a_guardrail_with_an_unusable_reply_fails_alone(reply: object) -> None:
    failed, blocked = _outcomes(
        _Guardrail("g", _returning(lambda _inputs: reply)), _Guardrail("blocker", _blocking_on_ana), frame=_RICH_FRAME
    )
    assert isinstance(failed, Failed), failed
    assert blocked == Blocked("blocker")


def test_a_guardrail_sees_the_request_as_it_would_on_v1_messages() -> None:
    seen: Final[list[object]] = []

    def reading_the_request(
        _guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        seen.append((data["messages"], data["proxy_server_request"]))
        return inputs

    _outcomes(_Guardrail("g", reading_the_request))
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "call Ana"}]}]
    body: Final = {"model": "", "messages": messages}
    assert seen == [(messages, {"url": "/v1/messages", "method": "POST", "headers": {}, "body": body})]


def test_a_redaction_inside_tool_call_arguments_is_a_redaction() -> None:
    def mask_arguments(
        _guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, _data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        inputs["tool_calls"][0]["function"]["arguments"] = '{"to": "[PERSON]"}'
        return inputs

    call: Final = {"type": "tool_use", "id": "toolu_1", "tool_name": "mail", "input": {"to": "Ana"}}
    assert _outcomes(_Guardrail("g", mask_arguments), frame=_frame(call)) == (Redacted("g", ()),)


def test_a_guardrail_that_skips_tool_results_on_the_gateway_skips_them_here() -> None:
    guardrail: Final = _Guardrail("g", _blocking_on_ana)
    frame: Final = _frame({"type": "text", "text": "hi"}, {"type": "tool_result", "content": "Ana", "is_error": False})
    assert _outcomes(guardrail, frame=frame) == (Blocked("g"),)
    setattr(guardrail, "skip_tool_message_in_guardrail", True)  # noqa: B010  # the registry sets it the same way
    assert _outcomes(guardrail, frame=frame) == (Passed("g"),)


def test_a_transcript_with_no_text_passes() -> None:
    assert _outcomes(_Guardrail("g", _raising(AssertionError("called"))), frame=_frame({"type": "hologram"})) == (
        Passed("g"),
    )
