import asyncio
import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Final

import pytest

import litellm
from litellm._logging import verbose_router_logger
from litellm.router_api import RoutingContext
from litellm.router_strategy.emissary_router.breaker import EMISSARY_BREAKER_THRESHOLD, ConsecutiveFailureBreaker
from litellm.router_strategy.emissary_router.client import (
    EmissaryCallFailure,
    EmissaryCandidate,
    EmissaryRouteResponse,
    EmissaryWarning,
)
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig
from litellm.router_strategy.emissary_router.emissary_router import EmissaryRouter
from litellm.router_strategy.emissary_router.state import (
    EMISSARY_ROUTE_STATE_METADATA_KEY,
    EmissaryPick,
    EmissaryRouteState,
    read_route_state,
    write_route_state,
)
from litellm.router_strategy.emissary_router.template import RouterConfigTemplate
from litellm.types.router import PreRoutingHookResponse
from litellm.types.utils import StandardLoggingRoutingDecision

ROUTER: Final = "emissary-a"
MESSAGES: Final = ({"role": "user", "content": "hi"},)
CONFIG: Final = EmissaryRouterConfig(
    router_model="router-1",
    models=(
        {"label": "opus", "model_group": "claude-opus", "effort_routing": True},
        {"label": "sonnet", "model_group": "claude-sonnet", "effort_routing": True},
        {"label": "haiku", "model_group": "claude-haiku"},
    ),
    default="opus",
)
LOGGING_SETTINGS: Final = pytest.mark.parametrize(
    ("globally_off", "request_params", "text_kept"),
    [
        pytest.param(False, {}, True, id="logging-on"),
        pytest.param(True, {}, False, id="global-off"),
        pytest.param(False, {"turn_off_message_logging": True}, False, id="request-off"),
        pytest.param(False, {"turn_off_message_logging": "True"}, False, id="key-or-team-off"),
        pytest.param(False, {"metadata": {"turn_off_message_logging": True}}, False, id="request-metadata-off"),
        pytest.param(True, {"turn_off_message_logging": False}, False, id="request-on-over-global-off"),
        pytest.param(True, {"turn_off_message_logging": "False"}, False, id="key-or-team-on-over-global-off"),
        pytest.param(
            False,
            {
                "turn_off_message_logging": "False",
                "litellm_metadata": {"headers": {"x-litellm-enable-message-redaction": True}},
            },
            False,
            id="key-or-team-on-over-redaction-header",
        ),
    ],
)
Result = EmissaryRouteResponse | EmissaryCallFailure


class FakeClient:
    def __init__(self, *results: Result) -> None:
        self.results: Final = list(results)
        self.bodies: Final[list[Mapping[str, object]]] = []

    async def route(self, body: Mapping[str, object]) -> Result:
        self.bodies.append(body)
        await asyncio.sleep(0)
        return self.results.pop(0)

    async def report_usage(
        self, decision_id: str, payload: Mapping[str, object], timeout_s: float
    ) -> None | EmissaryCallFailure:
        return None


class BrokenClient(FakeClient):
    async def route(self, body: Mapping[str, object]) -> Result:
        self.bodies.append(body)
        raise RuntimeError("broken-detail")


def deployment(group: str, model: str) -> Mapping[str, object]:
    return {"model_name": group, "litellm_params": {"model": model, "api_key": "k"}, "model_info": {"id": group}}


def template(name: str) -> RouterConfigTemplate:
    llm_router: Final = litellm.Router(
        model_list=[
            dict(deployment("claude-opus", "anthropic/claude-opus-4-5")),
            dict(deployment("claude-sonnet", "anthropic/claude-sonnet-4-5")),
            dict(deployment("claude-haiku", "anthropic/claude-haiku-4-5")),
        ]
    )
    return RouterConfigTemplate(name, CONFIG, RoutingContext(llm_router).registry)


def emissary(fake: FakeClient, name: str = ROUTER, breaker: ConsecutiveFailureBreaker | None = None) -> EmissaryRouter:
    return EmissaryRouter(name, CONFIG, fake, template(name), breaker)


def answer(*candidates: tuple[str, str, str | None], decision_id: str = "d1") -> EmissaryRouteResponse:
    return EmissaryRouteResponse(
        decision_id=decision_id,
        reason="cheapest capable",
        candidates=tuple(
            EmissaryCandidate(model=label, model_id=group, confidence=0.9, effort=effort)
            for label, group, effort in candidates
        ),
        warnings=(EmissaryWarning(code="no_session", message="no session found"),),
    )


def request(trace_id: str = "t1", litellm_metadata: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "litellm_trace_id": trace_id,
        "litellm_metadata": litellm_metadata if litellm_metadata is not None else {},
        "metadata": {"user": "provider-bound"},
        "proxy_server_request": {
            "body": {"model": ROUTER, "messages": list(MESSAGES)},
            "headers": {"user-agent": "claude-cli/2"},
        },
    }


async def hook(
    router: EmissaryRouter, kwargs: dict[str, object], call_type: str = "acompletion"
) -> PreRoutingHookResponse:
    response: Final = await router.async_pre_routing_hook(
        router.model_name, kwargs, messages=MESSAGES, call_type=call_type
    )
    assert response is not None
    return response


def decision(response: PreRoutingHookResponse) -> StandardLoggingRoutingDecision:
    assert response.routing_decision is not None
    return response.routing_decision


OPUS: Final = ("opus", "claude-opus", "high")
SONNET: Final = ("sonnet", "claude-sonnet", None)
HAIKU: Final = ("haiku", "claude-haiku", "low")
TIMEOUT: Final = EmissaryCallFailure("timeout")


@pytest.mark.asyncio
async def test_other_model_returns_none() -> None:
    fake: Final = FakeClient(answer(OPUS))

    response: Final = await emissary(fake).async_pre_routing_hook("claude-opus", request(), call_type="acompletion")

    assert response is None
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_first_call_serves_first_candidate_with_effort() -> None:
    fake: Final = FakeClient(answer(OPUS, SONNET))

    response: Final = await hook(emissary(fake), request())

    assert response.model == "claude-opus"
    assert response.messages == list(MESSAGES)
    assert response.litellm_params == {"reasoning_effort": "high"}
    assert decision(response) == {
        "router_type": "emissary",
        "router_model_name": ROUTER,
        "routed_model": "claude-opus",
        "emissary_router_model": "router-1",
        "emissary_attempt": 0,
        "emissary_decision_id": "d1",
        "emissary_reason": "cheapest capable",
        "emissary_warnings": ("no_session",),
        "emissary_candidates": (
            {"label": "opus", "model_group": "claude-opus", "confidence": 0.9, "effort": "high"},
            {"label": "sonnet", "model_group": "claude-sonnet", "confidence": 0.9, "effort": None},
        ),
    }
    assert fake.bodies[0]["router_config"] == template(ROUTER).current()


@pytest.mark.asyncio
async def test_state_carries_the_deciding_strategy_key() -> None:
    router: Final = emissary(FakeClient(answer(SONNET)))
    kwargs: Final = request()

    _ = await hook(router, kwargs)
    stored: Final = read_route_state(kwargs)

    assert stored is not None
    assert stored.strategy_key == router.strategy_key
    assert router.strategy_key != emissary(FakeClient()).strategy_key


@pytest.mark.asyncio
async def test_calls_walk_the_list_then_stay_on_last() -> None:
    fake: Final = FakeClient(answer(HAIKU, SONNET, OPUS))
    router: Final = emissary(fake)
    kwargs: Final = request()

    served: Final = [(await hook(router, kwargs)) for _ in range(4)]

    assert [response.model for response in served] == ["claude-haiku", "claude-sonnet", "claude-opus", "claude-opus"]
    assert [decision(response)["emissary_attempt"] for response in served] == [0, 1, 2, 2]
    assert len(fake.bodies) == 1


@pytest.mark.asyncio
async def test_effort_not_pinned_when_mapping_disables_it() -> None:
    response: Final = await hook(emissary(FakeClient(answer(HAIKU))), request())

    assert response.model == "claude-haiku"
    assert response.litellm_params is None


@pytest.mark.asyncio
async def test_unmapped_candidates_dropped() -> None:
    fake: Final = FakeClient(answer(("gpt", "gpt-group", None), SONNET))
    router: Final = emissary(fake)
    kwargs: Final = request()

    first: Final = await hook(router, kwargs)
    second: Final = await hook(router, kwargs)

    assert first.model == "claude-sonnet"
    assert second.model == "claude-sonnet"
    assert [c["model_group"] for c in decision(first)["emissary_candidates"]] == ["claude-sonnet"]
    assert "emissary_fallback_reason" not in decision(first)


@pytest.mark.asyncio
async def test_all_unmapped_fails_open() -> None:
    response: Final = await hook(emissary(FakeClient(answer(("gpt", "gpt-group", "high")))), request())

    assert response.model == "claude-opus"
    assert response.litellm_params is None
    assert decision(response)["routed_model"] == "claude-opus"
    assert decision(response)["emissary_fallback_reason"] == "no_mapped_candidate"
    assert decision(response)["emissary_decision_id"] == "d1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        EmissaryCallFailure("timeout"),
        EmissaryCallFailure("connection_error"),
        EmissaryCallFailure("http_5xx", 503),
        EmissaryCallFailure("unauthorized", 401),
        EmissaryCallFailure("invalid_router_config", 400, '[{"field": "default"}]'),
        EmissaryCallFailure("invalid_response", 422),
        EmissaryCallFailure("invalid_response", 200),
    ],
)
async def test_fail_open_reasons(failure: EmissaryCallFailure) -> None:
    fake: Final = FakeClient(failure)
    router: Final = emissary(fake)
    kwargs: Final = request()

    first: Final = await hook(router, kwargs)
    second: Final = await hook(router, kwargs)

    assert first.model == "claude-opus"
    assert first.litellm_params is None
    assert decision(first)["emissary_fallback_reason"] == failure.reason
    assert decision(first).get("emissary_error_status") == failure.status
    assert "emissary_decision_id" not in decision(first)
    assert second.model == "claude-opus"
    assert len(fake.bodies) == 1


@pytest.mark.asyncio
async def test_invalid_router_config_logs_detail_at_error(caplog: pytest.LogCaptureFixture) -> None:
    fake: Final = FakeClient(EmissaryCallFailure("invalid_router_config", 400, '[{"field": "default"}]'))

    with caplog.at_level("ERROR", logger=verbose_router_logger.name):
        await hook(emissary(fake), request())

    assert any(r.levelname == "ERROR" and '"field": "default"' in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@LOGGING_SETTINGS
@pytest.mark.parametrize(
    ("result", "service_text", "always_logged"),
    [
        (EmissaryCallFailure("invalid_router_config", 400, "quoted-text"), "quoted-text", "status 400"),
        (answer(SONNET), "no session found", "no_session"),
        (answer(SONNET, ("x", "quoted-group", None)), "quoted-group", "dropped 1 candidates"),
    ],
    ids=["failure-detail", "warning-message", "unmapped-group"],
)
async def test_service_text_is_logged_only_with_message_logging_on(
    result: Result,
    service_text: str,
    always_logged: str,
    globally_off: bool,
    request_params: Mapping[str, object],
    text_kept: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", globally_off)
    kwargs: Final = {**request(), **deepcopy(request_params)}

    with caplog.at_level("DEBUG", logger=verbose_router_logger.name):
        await hook(emissary(FakeClient(result)), kwargs)
    logged: Final = "\n".join(record.getMessage() for record in caplog.records)

    assert always_logged in logged
    assert (service_text in logged) is text_kept


@pytest.mark.asyncio
@pytest.mark.parametrize(("no_log_mode", "text_logged"), [("redact", False), ("skip", True)])
async def test_service_text_is_not_logged_for_a_no_log_request_that_redact_mode_logs(
    no_log_mode: str, text_logged: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    fake: Final = FakeClient(EmissaryCallFailure("invalid_router_config", 400, "quoted-text"))
    kwargs: Final = {**request(), "proxy_server_request": {"body": {"no-log": True}}}

    with caplog.at_level("DEBUG", logger=verbose_router_logger.name):
        await hook(emissary(fake), kwargs)
    logged: Final = "\n".join(record.getMessage() for record in caplog.records)

    assert "status 400" in logged
    assert ("quoted-text" in logged) is text_logged


@pytest.mark.asyncio
@LOGGING_SETTINGS
@pytest.mark.parametrize(
    "result", [answer(SONNET), answer(("gpt", "gpt-group", None))], ids=["decided", "no-mapped-candidate"]
)
async def test_reason_is_stored_only_with_message_logging_on(
    result: Result,
    globally_off: bool,
    request_params: Mapping[str, object],
    text_kept: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", globally_off)
    kwargs: Final = {**request(), **deepcopy(request_params)}

    _ = await hook(emissary(FakeClient(result)), kwargs)
    stored: Final = read_route_state(kwargs)

    assert stored is not None
    assert stored.decision_id == "d1"
    assert stored.reason == ("cheapest capable" if text_kept else None)


@pytest.mark.asyncio
async def test_repeated_groups_are_picked_once() -> None:
    fake: Final = FakeClient(answer(SONNET, *([("sonnet", "claude-sonnet", "high")] * 500), HAIKU))
    router: Final = emissary(fake)
    kwargs: Final = request()

    first: Final = await hook(router, kwargs)
    second: Final = await hook(router, kwargs)

    assert (first.model, second.model) == ("claude-sonnet", "claude-haiku")
    assert first.litellm_params is None
    assert [c["model_group"] for c in decision(first)["emissary_candidates"]] == ["claude-sonnet", "claude-haiku"]


@pytest.mark.asyncio
async def test_unexpected_routing_error_fails_open(caplog: pytest.LogCaptureFixture) -> None:
    fake: Final = BrokenClient()
    router: Final = emissary(fake)
    kwargs: Final = request()

    with caplog.at_level("ERROR", logger=verbose_router_logger.name):
        first: Final = await hook(router, kwargs)
        second: Final = await hook(router, kwargs)
    logged: Final = [record.getMessage() for record in caplog.records]

    assert (first.model, second.model) == ("claude-opus", "claude-opus")
    assert decision(first)["emissary_fallback_reason"] == "invalid_response"
    assert len(fake.bodies) == 1
    assert any("RuntimeError" in message for message in logged)
    assert not any("broken-detail" in message for message in logged)
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.asyncio
async def test_unsupported_call_type_fails_open_without_calling() -> None:
    fake: Final = FakeClient(answer(HAIKU))

    response: Final = await hook(emissary(fake), request(), call_type="aembedding")

    assert response.model == "claude-opus"
    assert decision(response)["emissary_fallback_reason"] == "unsupported_request_type"
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_breaker_opens_after_three_counted_failures() -> None:
    fake: Final = FakeClient(*([TIMEOUT] * EMISSARY_BREAKER_THRESHOLD))
    router: Final = emissary(fake, breaker=ConsecutiveFailureBreaker(EMISSARY_BREAKER_THRESHOLD, 30.0, lambda: 0.0))

    failed: Final = [(await hook(router, request(f"t{i}"))) for i in range(EMISSARY_BREAKER_THRESHOLD)]
    tripped: Final = await hook(router, request("t-open"))

    assert [decision(response)["emissary_fallback_reason"] for response in failed] == [
        "timeout"
    ] * EMISSARY_BREAKER_THRESHOLD
    assert tripped.model == "claude-opus"
    assert decision(tripped)["emissary_fallback_reason"] == "circuit_open"
    assert len(fake.bodies) == EMISSARY_BREAKER_THRESHOLD


@pytest.mark.asyncio
async def test_breaker_ignores_unauthorized_failures() -> None:
    unauthorized: Final = EmissaryCallFailure("unauthorized", 401)
    fake: Final = FakeClient(*([unauthorized] * EMISSARY_BREAKER_THRESHOLD), answer(HAIKU))
    router: Final = emissary(fake, breaker=ConsecutiveFailureBreaker(EMISSARY_BREAKER_THRESHOLD, 30.0, lambda: 0.0))

    for i in range(EMISSARY_BREAKER_THRESHOLD):
        await hook(router, request(f"t{i}"))
    after: Final = await hook(router, request("t-after"))

    assert after.model == "claude-haiku"
    assert len(fake.bodies) == EMISSARY_BREAKER_THRESHOLD + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reachable", [answer(HAIKU), EmissaryCallFailure("unauthorized", 401)])
async def test_breaker_count_resets_when_emissary_is_reachable(reachable: Result) -> None:
    fake: Final = FakeClient(TIMEOUT, TIMEOUT, reachable, TIMEOUT, TIMEOUT, answer(SONNET))
    router: Final = emissary(fake, breaker=ConsecutiveFailureBreaker(EMISSARY_BREAKER_THRESHOLD, 30.0, lambda: 0.0))

    served: Final = [(await hook(router, request(f"t{i}"))).model for i in range(6)]

    assert served[-1] == "claude-sonnet"
    assert len(fake.bodies) == 6


@pytest.mark.asyncio
async def test_decided_upstream() -> None:
    kwargs: Final = request()
    upstream: Final = EmissaryRouteState(
        router_model_name="emissary-a",
        strategy_key="upstream-strategy",
        trace_id="t1",
        decision_id="d-up",
        reason=None,
        picks=(EmissaryPick(label="haiku", model_group="claude-haiku", effort="low"),),
        warnings=(),
        fallback_reason=None,
        error_status=None,
        calls=1,
    )
    write_route_state(kwargs, upstream)
    fake: Final = FakeClient(answer(HAIKU))

    response: Final = await hook(emissary(fake, name="emissary-b"), kwargs)

    assert response.model == "claude-opus"
    assert response.litellm_params is None
    assert decision(response)["router_model_name"] == "emissary-b"
    assert decision(response)["emissary_fallback_reason"] == "decided_upstream"
    assert "emissary_decision_id" not in decision(response)
    assert fake.bodies == []
    assert read_route_state(kwargs) == upstream


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("picks", "calls"),
    [
        ((EmissaryPick(label="opus", model_group="not-mapped"),), 0),
        ((EmissaryPick(label="opus", model_group="claude-opus"), EmissaryPick(label="x", model_group="not-mapped")), 1),
    ],
    ids=["unmapped", "mapped-then-unmapped"],
)
async def test_forged_state_with_unmapped_group_is_ignored(picks: tuple[EmissaryPick, ...], calls: int) -> None:
    kwargs: Final = request()
    forged: Final = EmissaryRouteState(
        router_model_name=ROUTER,
        strategy_key="forged-strategy",
        trace_id="t1",
        decision_id="d-forged",
        reason=None,
        picks=picks,
        warnings=(),
        fallback_reason=None,
        error_status=None,
        calls=calls,
    )
    write_route_state(kwargs, forged)
    fake: Final = FakeClient(answer(SONNET, HAIKU))

    response: Final = await hook(emissary(fake), kwargs)

    assert len(fake.bodies) == 1
    assert response.model == "claude-sonnet"
    assert decision(response)["emissary_decision_id"] == "d1"
    stored: Final = read_route_state(kwargs)
    assert stored is not None
    assert stored.calls == 1
    assert stored.decision_id == "d1"
    assert [pick.model_group for pick in stored.picks] == ["claude-sonnet", "claude-haiku"]


@pytest.mark.asyncio
async def test_reused_metadata_dict_gets_a_fresh_decision() -> None:
    fake: Final = FakeClient(answer(HAIKU), answer(SONNET, decision_id="d2"))
    router: Final = emissary(fake)
    shared: Final[dict[str, object]] = {}

    first: Final = await hook(router, request("t1", shared))
    second: Final = await hook(router, request("t2", shared))

    assert first.model == "claude-haiku"
    assert second.model == "claude-sonnet"
    assert decision(second)["emissary_attempt"] == 0
    assert decision(second)["emissary_decision_id"] == "d2"
    assert len(fake.bodies) == 2


@pytest.mark.asyncio
async def test_state_goes_to_internal_bucket_not_provider_metadata() -> None:
    kwargs: Final = request()

    await hook(emissary(FakeClient(answer(OPUS))), kwargs)

    internal: Final = kwargs["litellm_metadata"]
    assert isinstance(internal, dict)
    assert EMISSARY_ROUTE_STATE_METADATA_KEY in internal
    assert kwargs["metadata"] == {"user": "provider-bound"}
    assert json.loads(json.dumps(internal))[EMISSARY_ROUTE_STATE_METADATA_KEY]["decision_id"] == "d1"


@pytest.mark.asyncio
async def test_state_falls_back_to_metadata_bucket_without_litellm_metadata() -> None:
    kwargs: Final[dict[str, object]] = {"litellm_trace_id": "t1", "metadata": {}}
    fake: Final = FakeClient(answer(HAIKU, SONNET))
    router: Final = emissary(fake)

    first: Final = await hook(router, kwargs)
    second: Final = await hook(router, kwargs)

    assert (first.model, second.model) == ("claude-haiku", "claude-sonnet")
    assert len(fake.bodies) == 1
    state: Final = read_route_state(kwargs)
    assert state is not None and state.calls == 2


def test_read_route_state_ignores_invalid_values() -> None:
    assert read_route_state({"litellm_metadata": {EMISSARY_ROUTE_STATE_METADATA_KEY: {"calls": "x"}}}) is None
    assert read_route_state({"metadata": "not a mapping"}) is None
    assert read_route_state({}) is None


@pytest.mark.asyncio
async def test_concurrent_requests_do_not_share_state() -> None:
    fake: Final = FakeClient(answer(HAIKU), answer(SONNET, decision_id="d2"))
    router: Final = emissary(fake)
    first_kwargs: Final = request("t1")
    second_kwargs: Final = request("t2")

    first, second = await asyncio.gather(hook(router, first_kwargs), hook(router, second_kwargs))

    assert (first.model, second.model) == ("claude-haiku", "claude-sonnet")
    assert (decision(first)["emissary_decision_id"], decision(second)["emissary_decision_id"]) == ("d1", "d2")
    assert (await hook(router, first_kwargs)).model == "claude-haiku"
    assert (await hook(router, second_kwargs)).model == "claude-sonnet"
