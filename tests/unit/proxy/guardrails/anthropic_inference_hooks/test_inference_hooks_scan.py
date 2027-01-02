import asyncio
import copy
import json
import uuid
from collections.abc import Callable, Mapping
from typing import Final, Literal

import httpx
import pytest
from fastapi import HTTPException
from pydantic import JsonValue

from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException, ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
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
from litellm.proxy.guardrails.guardrail_hooks.crowdstrike_aidr.crowdstrike_aidr import CrowdStrikeAIDRHandler
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import GenericGuardrailAPI
from litellm.proxy.guardrails.guardrail_hooks.grayswan.grayswan import GraySwanGuardrail
from litellm.proxy.guardrails.guardrail_hooks.headroom.headroom import HeadroomGuardrail
from litellm.proxy.guardrails.guardrail_hooks.model_armor.model_armor import ModelArmorGuardrail
from litellm.proxy.guardrails.guardrail_hooks.noma.noma_v2 import NomaV2Guardrail
from litellm.proxy.guardrails.guardrail_hooks.panw_prisma_airs.panw_prisma_airs import PanwPrismaAirsHandler
from litellm.proxy.guardrails.guardrail_hooks.promptguard.promptguard import PromptGuardGuardrail
from litellm.proxy.guardrails.guardrail_hooks.realmlabs.realmlabs import APP_ID_PARAM, RealmLabsGuardrail
from litellm.proxy.guardrails.guardrail_hooks.reco.reco import RecoGuardrail
from litellm.proxy.guardrails.guardrail_hooks.singulr.singulr import SingulrGuardrail
from litellm.proxy.guardrails.guardrail_hooks.straiker.straiker import StraikerGuardrail
from litellm.proxy.guardrails.guardrail_hooks.vigil_guard.vigil_guard import VigilGuardGuardrail
from litellm.proxy.guardrails.guardrail_hooks.wingback.wingback import WingbackGuardrail
from litellm.proxy.guardrails.guardrail_hooks.xecguard.xecguard import XecGuardGuardrail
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


def test_a_tag_scoped_guardrail_without_a_license_fails_the_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)
    tagged: Final = _Guardrail("tagged")
    tagged.event_hook = Mode(tags={"finance": "pre_call"})
    selected: Final = select_guardrails(_settings(), (tagged, _Guardrail("blocker", _blocking_on_ana)))
    runs: Final = asyncio.run(scan_frame(selected, _frame({"type": "text", "text": "call Ana"})))
    assert [(type(run.outcome), run.outcome.guardrail) for run in runs] == [(Failed, "tagged"), (Blocked, "blocker")]


@pytest.mark.parametrize("scope", ["streaming", "non_streaming"])
def test_a_guardrail_for_one_kind_of_stream_runs(scope: str) -> None:
    guardrail: Final = _Guardrail("scoped")
    guardrail.apply_stream_scope(scope)
    assert select_guardrails(_settings(), (guardrail,)) == (guardrail,)


@pytest.mark.parametrize("mode", [GuardrailEventHooks.pre_call, Mode(tags={"finance": "pre_call"})])
@pytest.mark.parametrize("listed", [(), ("squeeze",)])
def test_a_compression_guardrail_never_runs(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...], mode: GuardrailEventHooks | Mode
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)
    compressor: Final = HeadroomGuardrail(
        api_base="http://compressor.invalid",
        guardrail_name="squeeze",
        event_hook=mode,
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


def test_a_listed_guardrail_that_loads_after_startup_is_used_from_then_on() -> None:
    settings: Final = _settings("late")
    assert select_guardrails(settings, ()) == (UnknownGuardrail("late"),)
    late: Final = _Guardrail("late", default_on=False)
    assert select_guardrails(settings, (late,)) == (late,)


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


_BASE: Final = "https://scanner.invalid"


async def _access_token() -> tuple[str, str]:
    return "synthetic-token", "synthetic-project"


_BLOCKED: Final = {"action": "BLOCKED", "blocked_reason": "policy"}
_FAILING_OPEN: Final[Mapping[str, tuple[Callable[[], CustomGuardrail], JsonValue]]] = {
    "generic": (
        lambda: GenericGuardrailAPI(guardrail_name="g", api_base=_BASE, fail_on_error=False, num_retries=0),
        _BLOCKED,
    ),
    "reco": (
        lambda: RecoGuardrail(
            guardrail_name="g", api_base=_BASE, reco_tenant_id=str(uuid.UUID(int=1)), fail_on_error=False
        ),
        _BLOCKED,
    ),
    "wingback": (lambda: WingbackGuardrail(guardrail_name="g", api_base=_BASE, fail_on_error=False), _BLOCKED),
    "realmlabs": (
        lambda: RealmLabsGuardrail(
            guardrail_name="g",
            api_base=_BASE,
            additional_provider_specific_params={APP_ID_PARAM: "a"},
            fail_on_error=False,
        ),
        _BLOCKED,
    ),
    "straiker": (
        lambda: StraikerGuardrail(guardrail_name="g", api_key="k", api_base=_BASE, max_retries=0, fail_on_error=False),
        _BLOCKED,
    ),
    "crowdstrike": (
        lambda: CrowdStrikeAIDRHandler(guardrail_name="g", api_key="k", api_base=_BASE, fail_on_error=False),
        {"result": {"blocked": True}},
    ),
    "promptguard": (
        lambda: PromptGuardGuardrail(guardrail_name="g", api_key="k", api_base=_BASE, block_on_error=False),
        {"decision": "block"},
    ),
    "singulr": (
        lambda: SingulrGuardrail(
            guardrail_name="g",
            singulr_api_key="k",
            singulr_api_base=_BASE,
            singulr_application_id="a",
            singulr_guardrail_id="s",
            block_on_error=False,
        ),
        {"should_block": True},
    ),
    "xecguard": (
        lambda: XecGuardGuardrail(
            guardrail_name="g", api_key="k", api_base=_BASE, policy_names=["p"], block_on_error=False
        ),
        {"decision": "UNSAFE"},
    ),
    "panw": (
        lambda: PanwPrismaAirsHandler(
            guardrail_name="g", api_key="k", api_base=_BASE, profile_name="p", fallback_on_error="allow"
        ),
        {"action": "block", "category": "malicious"},
    ),
    "grayswan": (
        lambda: GraySwanGuardrail(guardrail_name="g", api_key="k", api_base=_BASE, on_flagged_action="block"),
        {"violation": 1.0},
    ),
    "noma": (
        lambda: NomaV2Guardrail(guardrail_name="g", api_key="k", api_base=_BASE, block_failures=False),
        _BLOCKED,
    ),
    "model_armor": (
        lambda: ModelArmorGuardrail(
            guardrail_name="g",
            template_id="t",
            project_id="p",
            api_endpoint=_BASE,
            access_token_provider=_access_token,
            fail_on_error=False,
        ),
        {
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "invocationResult": "SUCCESS",
                "filterResults": {
                    "rai": {"raiFilterResult": {"executionState": "EXECUTION_SUCCESS", "matchState": "MATCH_FOUND"}}
                },
            }
        },
    ),
    "vigil": (
        lambda: VigilGuardGuardrail(guardrail_name="g", api_key="k", api_base=_BASE, unreachable_fallback="fail_open"),
        {"decision": "BLOCKED"},
    ),
}


def _served_by(guardrail: CustomGuardrail, service: Callable[[httpx.Request], httpx.Response]) -> CustomGuardrail:
    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(service))
    client: Final = "http_client" if isinstance(guardrail, PanwPrismaAirsHandler) else "async_handler"
    setattr(guardrail, client, handler)  # noqa: B010  # each class declares its own client attribute
    return guardrail


def _unreachable(_request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused")


@pytest.mark.parametrize("vendor", _FAILING_OPEN)
def test_an_outage_is_a_failure_here_whatever_the_guardrail_does_on_the_gateway(vendor: str) -> None:
    guardrail: Final = _served_by(_FAILING_OPEN[vendor][0](), _unreachable)
    configured: Final = dict(vars(guardrail))
    (outcome,) = _outcomes(guardrail)
    assert isinstance(outcome, Failed), outcome
    assert vars(guardrail) == configured


@pytest.mark.parametrize("vendor", _FAILING_OPEN)
def test_a_guardrail_set_to_fail_open_still_blocks(vendor: str) -> None:
    build, reply = _FAILING_OPEN[vendor]
    assert _outcomes(_served_by(build(), lambda _request: httpx.Response(200, json=reply))) == (Blocked("g"),)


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


@pytest.mark.parametrize(
    "change",
    [
        lambda inputs: {**inputs, "texts": ["not allowed"]},
        lambda inputs: {**copy.deepcopy(inputs), "texts": inputs["texts"][1:]},
        lambda inputs: {"texts": inputs["texts"][1:]},
    ],
    ids=["one_message_for_all", "fewer_texts_beside_an_equal_copy", "fewer_texts_alone"],
)
def test_a_guardrail_that_returns_fewer_texts_wanted_to_redact(
    change: Callable[[GenericGuardrailAPIInputs], object],
) -> None:
    assert _outcomes(_Guardrail("g", _returning(change)), frame=_RICH_FRAME) == (Redacted("g", ()),)


def test_a_guardrail_that_replaces_a_message_in_the_original_list_redacted_it() -> None:
    def mask(inputs: GenericGuardrailAPIInputs) -> GenericGuardrailAPIInputs:
        inputs["structured_messages"][0] = {"role": "user", "content": "[MASKED]"}
        return inputs

    assert _outcomes(_Guardrail("mask", _returning(mask))) == (Redacted("mask", ()),)


def _dropping_the_first_call_in_place(inputs: GenericGuardrailAPIInputs) -> GenericGuardrailAPIInputs:
    del inputs["tool_calls"][0]
    return inputs


@pytest.mark.parametrize(
    "change",
    [
        lambda inputs: {**inputs, "tool_calls": inputs["tool_calls"][:1]},
        lambda inputs: {**copy.deepcopy(inputs), "tool_calls": inputs["tool_calls"][1:]},
        lambda inputs: {"tool_calls": inputs["tool_calls"][:1]},
        lambda inputs: {**inputs, "tool_calls": [*inputs["tool_calls"], inputs["tool_calls"][0]]},
        _dropping_the_first_call_in_place,
    ],
    ids=["fewer", "fewer_beside_an_equal_copy", "fewer_alone", "more", "fewer_in_place"],
)
@pytest.mark.parametrize("frame_type", ["prompt", "tool_call"])
def test_a_guardrail_that_returns_another_number_of_tool_calls_wanted_to_redact(
    frame_type: str, change: Callable[[GenericGuardrailAPIInputs], object]
) -> None:
    frame: Final = _frame(
        {"type": "tool_use", "id": "toolu_1", "tool_name": "mail", "input": {"to": "Ana"}},
        {"type": "tool_use", "id": "toolu_2", "tool_name": "search", "input": {"query": "Bo"}},
        frame_type=frame_type,
    )
    assert _outcomes(_Guardrail("g", _returning(change)), frame=frame) == (Redacted("g", ()),)


def test_tool_calls_returned_for_a_frame_without_any_are_not_a_redaction() -> None:
    call: Final = {"id": "x", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    inventing: Final = _Guardrail("g", _returning(lambda inputs: {**inputs, "tool_calls": [call]}))
    assert _outcomes(inventing) == (Passed("g"),)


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


def _recipients(data: dict[str, object]) -> list[str]:
    messages: Final = data["messages"]
    assert isinstance(messages, list)
    return next(block for block in messages[0]["content"] if block["type"] == "tool_use")["input"]["to"]


def test_masking_a_nested_tool_argument_in_place_is_a_redaction_no_other_guardrail_sees() -> None:
    def mask_in_place(
        _guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        _recipients(data)[0] = "[PERSON]"
        return inputs

    def block_on_ana(
        _guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        if "Ana" in _recipients(data):
            raise HTTPException(status_code=400, detail="blocked")
        return inputs

    call: Final = {"type": "tool_use", "id": "toolu_1", "tool_name": "mail", "input": {"to": ["Ana"]}}
    outcomes: Final = _outcomes(
        _Guardrail("masker", mask_in_place), _Guardrail("blocker", block_on_ana), frame=_frame(call)
    )
    assert outcomes == (Redacted("masker", ()), Blocked("blocker"))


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


def test_a_guardrail_with_nothing_to_close_is_called_itself() -> None:
    called: Final[list[CustomGuardrail]] = []

    def recording(
        guardrail: _Guardrail, inputs: GenericGuardrailAPIInputs, _data: dict[str, object]
    ) -> GenericGuardrailAPIInputs:
        called.append(guardrail)
        return inputs

    guardrail: Final = _Guardrail("g", recording)
    _outcomes(guardrail)
    assert called == [guardrail]
