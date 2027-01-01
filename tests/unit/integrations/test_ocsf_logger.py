import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm.integrations.ocsf_logger import OCSFSecurityEventLogger
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.utils import REJECTED_BEFORE_REQUEST_SETUP, REJECTED_BEFORE_REQUEST_SETUP_KEY

AUTHENTICATION: Final = 3002
DETECTION_FINDING: Final = 2004
API_ACTIVITY: Final = 6003
ROUTE: Final = "/v1/chat/completions"
KEY_HASH: Final = "a" * 64
PROMPT_TEXT: Final = "the launch code is swordfish"
GATE: Final = {REJECTED_BEFORE_REQUEST_SETUP_KEY: REJECTED_BEFORE_REQUEST_SETUP}
KEY: Final = UserAPIKeyAuth(api_key=KEY_HASH, user_id="alice", team_id="red", request_route=ROUTE)
CLIENT: Final = {"requester_ip_address": "203.0.113.7", "user_agent": "soc-demo/1.0"}


def _payload(**fields: object) -> dict[str, object]:
    return {
        "id": "req-1",
        "trace_id": "trace-1",
        "endTime": 1700000000.5,
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
        "response": PROMPT_TEXT,
        **CLIENT,
        **fields,
    }


def _guardrail(status: str = "guardrail_intervened", **fields: object) -> dict[str, object]:
    return {
        "guardrail_name": "pii",
        "guardrail_id": "gd-1",
        "guardrail_provider": "presidio",
        "guardrail_status": status,
        "masked_entity_count": {},
        **fields,
    }


def _bad_key(code: int = 401) -> ProxyException:
    return ProxyException(message="Invalid key", type="auth_error", param="key", code=code)


async def _failed(
    exception: Exception,
    payload: Mapping[str, object] | None = None,
    key: UserAPIKeyAuth = KEY,
    **request_data: object,
) -> tuple[dict[str, object], ...]:
    written: Final[list[str]] = []
    metadata: Final = CLIENT if payload is None or request_data else {"requester_ip_address": "198.51.100.1"}
    data: Final = {"metadata": metadata, **request_data}
    await OCSFSecurityEventLogger(sink=written.append).async_post_call_failure_hook(
        request_data=data if payload is None else {**data, "standard_logging_object": payload},
        original_exception=exception,
        user_api_key_dict=key,
    )
    return tuple(json.loads(line) for line in "".join(written).splitlines())


async def _succeeded(*guardrails: dict[str, object]) -> tuple[dict[str, object], ...]:
    written: Final[list[str]] = []
    payload: Final = _payload(
        guardrail_information=list(guardrails),
        metadata={
            "user_api_key_hash": KEY_HASH,
            "user_api_key_user_id": "alice",
            "user_api_key_team_id": "red",
            "user_api_key_request_route": ROUTE,
        },
    )
    await OCSFSecurityEventLogger(sink=written.append).async_log_success_event(
        {"standard_logging_object": payload}, None, None, None
    )
    return tuple(json.loads(line) for line in "".join(written).splitlines())


def _ocsf_core(event: Mapping[str, object], class_uid: int, category_uid: int) -> None:
    assert event["class_uid"] == class_uid
    assert event["category_uid"] == category_uid
    assert event["activity_id"] == 1
    assert event["type_uid"] == class_uid * 100 + 1
    assert event["severity_id"] in (2, 3)
    assert event["metadata"]["version"] == "1.5.0"
    assert event["metadata"]["product"]["vendor_name"] == "LiteLLM"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "payload", "marker"),
    [(ROUTE, _payload(), GATE), ("/key/generate", None, {})],
    ids=["inference_route", "admin_route_without_payload"],
)
async def test_rejected_key_is_one_authentication_failure_naming_the_caller(
    route: str, payload: dict[str, object] | None, marker: dict[str, object]
) -> None:
    (event,) = await _failed(_bad_key(), payload, KEY.model_copy(update={"request_route": route}), **marker)

    _ocsf_core(event, AUTHENTICATION, 3)
    assert (event["status_id"], event["status_code"]) == (2, "401")
    assert event["src_endpoint"] == {"ip": "203.0.113.7"}
    assert event["http_request"] == {"url": {"path": route}, "user_agent": "soc-demo/1.0"}
    assert event["actor"]["session"] == {"credential_uid": KEY_HASH}
    assert event["user"] == {"uid": "alice", "groups": [{"uid": "red"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected_key", ["hunter2-not-sk-shaped", "A" * 64, "a" * 63])
async def test_rejected_key_in_clear_text_is_never_written(rejected_key: str) -> None:
    events: Final = await _failed(_bad_key(), key=UserAPIKeyAuth(api_key=rejected_key, request_route=ROUTE), **GATE)

    assert rejected_key not in json.dumps(events)
    assert len(events[0]["actor"]["session"]["credential_uid"]) == 64


@pytest.mark.asyncio
async def test_same_rejected_key_correlates_and_different_keys_do_not() -> None:
    uids: Final = [
        (await _failed(_bad_key(), key=UserAPIKeyAuth(api_key=key)))[0]["actor"]["session"]["credential_uid"]
        for key in ("guess-1", "guess-1", "guess-2")
    ]
    assert uids[0] == uids[1] != uids[2]


@pytest.mark.asyncio
async def test_request_without_any_key_still_names_a_user_and_actor() -> None:
    (event,) = await _failed(_bad_key(), key=UserAPIKeyAuth())

    assert event["user"] == {"name": "unknown"}
    assert event["actor"] == {"user": {"name": "unknown"}}


@pytest.mark.asyncio
async def test_bare_exception_from_custom_auth_is_an_authentication_failure_only_at_the_gate() -> None:
    assert [event["class_uid"] for event in await _failed(Exception("no"), **GATE)] == [AUTHENTICATION]
    assert await _failed(Exception("no"), **{REJECTED_BEFORE_REQUEST_SETUP_KEY: True}) == ()
    assert await _failed(ValueError("bad body"), **GATE) == ()


@pytest.mark.asyncio
async def test_401_relayed_from_a_pass_through_upstream_is_not_a_rejected_key() -> None:
    assert await _failed(HTTPException(status_code=401, detail="upstream said no")) == ()


@pytest.mark.asyncio
async def test_client_cannot_spoof_its_address() -> None:
    (event,) = await _failed(
        _bad_key(), metadata={"requester_ip_address": "198.51.100.1"}, litellm_metadata=CLIENT, **GATE
    )
    assert event["src_endpoint"] == {"ip": "203.0.113.7"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception", "error"),
    [
        (
            litellm.AuthenticationError(message="bad upstream key", llm_provider="openai", model="m"),
            {"error_code": "401", "llm_provider": "openai"},
        ),
        (
            litellm.RateLimitError(message="slow down", llm_provider="openai", model="m"),
            {"error_code": "429", "llm_provider": "openai", "error_rate_limit_category": "vendor_rate_limit"},
        ),
        (
            litellm.BadRequestError(message="invalid", llm_provider="openai", model="m"),
            {"error_code": "422", "llm_provider": "openai"},
        ),
        (HTTPException(status_code=403), {"error_code": "403"}),
    ],
    ids=["provider_401", "provider_429", "provider_422", "proxy_403"],
)
async def test_provider_errors_are_not_security_events(exception: Exception, error: dict[str, object]) -> None:
    assert await _failed(exception, _payload(error_information=error)) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["litellm_rate_limit", "litellm_batch_rate_limit"])
@pytest.mark.parametrize("status_code", ["422", "429", "402"])
async def test_litellm_denial_is_api_activity_whatever_status_the_operator_configured(
    category: str, status_code: str
) -> None:
    (event,) = await _failed(
        litellm.BudgetExceededError(current_cost=2, max_budget=1),
        _payload(
            error_information={
                "error_code": status_code,
                "llm_provider": "openai",
                "error_rate_limit_category": category,
                "error_rate_limit_type": "budget",
                "error_budget_entity_type": "team",
                "error_budget_entity_id": "red",
            }
        ),
    )

    _ocsf_core(event, API_ACTIVITY, 6)
    assert (event["status_id"], event["status_code"], event["action_id"]) == (2, status_code, 2)
    assert event["api"]["operation"] == ROUTE
    assert event["src_endpoint"] == {"ip": "203.0.113.7"}
    assert event["metadata"]["profiles"] == ["security_control"]
    assert event["unmapped"]["litellm"] == {
        "rate_limit_category": category,
        "rate_limit_type": "budget",
        "budget_entity_type": "team",
        "budget_entity_id": "red",
    }


@pytest.mark.asyncio
async def test_guardrail_block_is_a_denied_finding_without_prompt_text() -> None:
    quoting: Final = {
        field: PROMPT_TEXT for field in ("guardrail_request", "guardrail_response", "match_details", "classification")
    }
    (event,) = await _failed(
        HTTPException(status_code=400, detail=PROMPT_TEXT),
        _payload(
            error_information={"error_code": "400", "error_message": PROMPT_TEXT},
            guardrail_information=[
                _guardrail(confidence_score=0.97, risk_score=8.5, violation_categories=["SSN"], **quoting)
            ],
        ),
    )

    _ocsf_core(event, DETECTION_FINDING, 2)
    assert (event["action_id"], event["action"], event["severity_id"]) == (2, "Denied", 3)
    assert event["confidence_score"] == 97
    assert event["unmapped"]["litellm"]["risk_score"] == 8.5
    assert event["finding_info"]["types"] == ["SSN"]
    assert event["finding_info"]["analytic"]["uid"] == "gd-1"
    assert event["evidences"][0]["actor"]["user"]["uid"] == "alice"
    assert event["evidences"][0]["src_endpoint"] == {"ip": "203.0.113.7"}
    assert PROMPT_TEXT not in json.dumps(event)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail", "action"),
    [
        (_guardrail("success", masked_entity_count={"SSN": 1}), (4, "Modified")),
        (_guardrail("guardrail_intervened"), (4, "Modified")),
        (_guardrail("guardrail_flagged"), (3, "Observed")),
    ],
    ids=["masked_but_reported_as_success", "intervened", "flagged"],
)
async def test_request_that_succeeds_after_a_guardrail_acted_is_reported(
    guardrail: dict[str, object], action: tuple[int, str]
) -> None:
    (event,) = await _succeeded(guardrail)

    _ocsf_core(event, DETECTION_FINDING, 2)
    assert (event["action_id"], event["action"]) == action
    assert event["evidences"][0]["actor"] == {
        "user": {"uid": "alice", "groups": [{"uid": "red"}]},
        "session": {"credential_uid": KEY_HASH},
    }


@pytest.mark.asyncio
async def test_guardrails_that_found_nothing_are_silent_and_the_rest_get_their_own_finding() -> None:
    events: Final = await _succeeded(
        _guardrail("success"),
        _guardrail("success", masked_entity_count={"SSN": 0}),
        _guardrail("not_run"),
        _guardrail("guardrail_failed_to_respond"),
        _guardrail("guardrail_flagged"),
        _guardrail("guardrail_flagged"),
    )

    assert len({event["finding_info"]["uid"] for event in events}) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "classes_and_actions"),
    [
        ({"error_code": "500", "llm_provider": "openai"}, [(DETECTION_FINDING, 4)]),
        (
            {"error_code": "429", "error_rate_limit_category": "litellm_rate_limit"},
            [(API_ACTIVITY, 2), (DETECTION_FINDING, 4)],
        ),
    ],
    ids=["provider_failed", "rate_limited"],
)
async def test_guardrail_that_changed_a_request_which_failed_for_another_reason_did_not_deny_it(
    error: dict[str, object], classes_and_actions: list[tuple[int, int]]
) -> None:
    events: Final = await _failed(
        RuntimeError("failed"), _payload(error_information=error, guardrail_information=[_guardrail()])
    )
    assert [(event["class_uid"], event["action_id"]) for event in events] == classes_and_actions


@pytest.mark.asyncio
async def test_malformed_fields_do_not_hide_the_event() -> None:
    (event,) = await _failed(
        _bad_key(),
        _payload(trace_id={"not": "text"}, endTime="soon", guardrail_information="none", error_information=[1]),
        **GATE,
    )

    assert event["class_uid"] == AUTHENTICATION
    assert "correlation_uid" not in event["metadata"]
    assert event["metadata"]["uid"] == "req-1"


@pytest.mark.asyncio
async def test_event_time_is_the_request_end_in_milliseconds() -> None:
    (event,) = await _failed(_bad_key(), _payload(), **GATE)
    assert event["time"] == 1700000000500


@pytest.fixture
def ocsf_callback(monkeypatch: pytest.MonkeyPatch) -> Callable[[], object]:
    from litellm.litellm_core_utils import litellm_logging

    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    return lambda: litellm_logging._init_custom_logger_compatible_class("ocsf", None, None)


@pytest.mark.asyncio
async def test_ocsf_callback_name_appends_one_json_line_per_event_to_the_configured_file(
    ocsf_callback: Callable[[], object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_file: Final = tmp_path / "ocsf.jsonl"
    monkeypatch.setenv("LITELLM_OCSF_LOG_FILE", str(log_file))
    logger: Final = ocsf_callback()
    assert isinstance(logger, OCSFSecurityEventLogger)
    assert ocsf_callback() is logger

    for _ in range(2):
        await logger.async_post_call_failure_hook({"metadata": CLIENT, **GATE}, _bad_key(), KEY)

    lines: Final = log_file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["class_uid"] for line in lines] == [AUTHENTICATION, AUTHENTICATION]


@pytest.mark.asyncio
async def test_events_go_to_stdout_without_a_configured_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LITELLM_OCSF_LOG_FILE", raising=False)
    await OCSFSecurityEventLogger().async_post_call_failure_hook({"metadata": CLIENT, **GATE}, _bad_key(), KEY)
    assert json.loads(capsys.readouterr().out)["class_uid"] == AUTHENTICATION


@pytest.mark.asyncio
async def test_unwritable_log_file_does_not_break_the_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LITELLM_OCSF_LOG_FILE", str(tmp_path / "missing" / "ocsf.jsonl"))
    logger: Final = OCSFSecurityEventLogger()
    assert await logger.async_post_call_failure_hook({"metadata": CLIENT, **GATE}, _bad_key(), KEY) is None
