import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from itertools import chain
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from starlette.requests import Request

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.router_api import ChangeSet
from litellm.router_strategy.emissary_router.state import read_route_state
from litellm.router_strategy.emissary_router.usage_reporter import EmissaryUsageReporter
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.router import RetryPolicy

ROUTER: Final = "emissary-coding"
EMISSARY_ROUTE: Final = "https://e.test/v1/route"
EMISSARY_USAGE: Final = "https://e.test/v1/route/d1/usage"
LEAK_MARKER: Final = "leak-check-marker"
MESSAGES: Final = [{"role": "user", "content": "Fix the failing test"}]
MAPPINGS: Final = (
    {"label": "haiku", "model_group": "claude-haiku"},
    {"label": "sonnet", "model_group": "claude-sonnet"},
    {"label": "opus", "model_group": "claude-opus"},
)
EVENT_TIMEOUT_SECONDS: Final = 5
INTERNAL_SERVER_ERROR: Final = "litellm.InternalServerError"
USAGE_POLL_STEPS: Final = 40
USAGE_POLL_SECONDS: Final = 0.05
USAGE_SETTLE_SECONDS: Final = 0.2
CLIENT_REQUEST: Final = {"model": ROUTER, "messages": MESSAGES, "temperature": 0.2}
CLIENT_HEADER_MARKERS: Final = {
    "authorization": "authorization-marker",
    "x-api-key": "x-api-key-marker",
    "cookie": "cookie-marker",
}
IDENTITY_MARKER: Final = "identity-marker"
REASON_MARKER: Final = "reason-marker"


def ranked(*labels: str, decision_id: str = "d1") -> Mapping[str, object]:
    return {
        "decision_id": decision_id,
        "candidates": [{"model": label, "model_id": f"claude-{label}"} for label in labels],
    }


def deployment(group: str, reply: object, **params: object) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": f"anthropic/{group}-5-5", "api_key": "k", "mock_response": reply, **params},
    }


def targets(*haiku: dict[str, object]) -> list[dict[str, object]]:
    return [
        *(haiku or (deployment("claude-haiku", INTERNAL_SERVER_ERROR),)),
        deployment("claude-sonnet", "sonnet"),
        deployment("claude-opus", "opus"),
    ]


def marker(
    mappings: Sequence[Mapping[str, str]] = MAPPINGS,
    api_key: str = "k",
    api_base: str = "https://e.test",
    tags: Sequence[str] = (),
) -> dict[str, object]:
    return {
        "model_name": ROUTER,
        "litellm_params": {
            "model": "auto_router/emissary",
            "api_key": api_key,
            "api_base": api_base,
            "emissary_router_config": {"router_model": "router-1", "models": list(mappings), "default": "opus"},
            **({"tags": list(tags)} if tags else {}),
        },
    }


def llm_router(
    *, retry_policy: bool, haiku: Sequence[dict[str, object]] = (), api_key: str = "k"
) -> litellm.Router:
    return litellm.Router(
        model_list=[*targets(*haiku), marker(api_key=api_key)],
        fallbacks=[{ROUTER: ["claude-opus"]}],
        model_group_retry_policy={ROUTER: RetryPolicy(InternalServerErrorRetries=2)} if retry_policy else {},
    )


async def served(router: litellm.Router) -> object:
    response: Final = await router.acompletion(model=ROUTER, messages=MESSAGES)
    return response.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response


class SuccessCapture(CustomLogger):
    def __init__(self, message_logging: bool = True) -> None:
        super().__init__(message_logging=message_logging)
        self.events: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.events.put_nowait(kwargs)

    async def next_event(self) -> dict[str, object]:
        return await asyncio.wait_for(self.events.get(), timeout=EVENT_TIMEOUT_SECONDS)


def captured(message_logging: bool = True) -> SuccessCapture:
    capture: Final = SuccessCapture(message_logging)
    litellm.logging_callback_manager.add_litellm_callback(capture)
    return capture


async def eventually(condition: Callable[[], bool]) -> bool:
    for _ in range(USAGE_POLL_STEPS):
        if condition():
            return True
        await asyncio.sleep(USAGE_POLL_SECONDS)
    return condition()


def usage_reporter_keys() -> list[str]:
    return [callback.strategy_key for callback in litellm.callbacks if isinstance(callback, EmissaryUsageReporter)]


def strategy_keys(*routers: litellm.Router) -> list[str]:
    registered: Final = chain.from_iterable(router.registry().plugins("emissary").get(ROUTER, []) for router in routers)
    return [tagged.strategy.strategy_key for tagged in registered]


def emissary_at(mock: respx.MockRouter, host: str) -> tuple[respx.Route, respx.Route]:
    return (
        mock.post(f"https://{host}.test/v1/route").respond(200, json=ranked("sonnet", decision_id=f"d-{host}")),
        mock.post(url__regex=rf"^https://{host}\.test/v1/route/[^/]+/usage$").respond(202),
    )


def logged_params(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = kwargs["litellm_params"]
    assert isinstance(params, dict)
    return params


def client_http_request() -> Request:
    headers: Final = (
        (b"content-type", b"application/json"),
        (b"user-agent", b"claude-cli/2"),
        (b"x-litellm-tags", IDENTITY_MARKER.encode()),
        *((name.encode(), value.encode()) for name, value in CLIENT_HEADER_MARKERS.items()),
    )
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": list(headers),
            "client": ("127.0.0.1", 1),
            "server": ("localhost", 80),
        }
    )


async def proxy_data() -> dict[str, object]:
    caller: Final = UserAPIKeyAuth(
        api_key=f"{IDENTITY_MARKER}-key-hash",
        user_id=f"{IDENTITY_MARKER}-user",
        user_email=f"{IDENTITY_MARKER}@example.com",
        team_id=f"{IDENTITY_MARKER}-team",
    )
    return await add_litellm_data_to_request(
        data={
            **CLIENT_REQUEST,
            "extra_headers": {"x-trace": IDENTITY_MARKER},
            "extra_body": {"api_key": "k"},
            "metadata": {"tag": IDENTITY_MARKER},
        },
        request=client_http_request(),
        user_api_key_dict=caller,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )


def own_reporter(router: litellm.Router) -> EmissaryUsageReporter:
    (key,) = strategy_keys(router)
    return next(
        callback
        for callback in litellm.callbacks
        if isinstance(callback, EmissaryUsageReporter) and callback.strategy_key == key
    )


@pytest.fixture
def emissary_http(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> respx.MockRouter:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock


@pytest.mark.asyncio
async def test_with_retry_policy_retry_serves_next_candidate(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))

    assert await served(llm_router(retry_policy=True)) == "sonnet"
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_without_retry_policy_first_failure_goes_to_router_fallback(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=False)) == "opus"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.call_count == 1
    assert state is not None
    assert state.calls == 1


@pytest.mark.asyncio
async def test_order_levels_do_not_advance_the_list(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))
    capture: Final = captured()
    haiku: Final = (
        deployment("claude-haiku", INTERNAL_SERVER_ERROR, order=1),
        deployment("claude-haiku", "haiku-2", order=2),
    )

    assert await served(llm_router(retry_policy=False, haiku=haiku)) == "haiku-2"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.call_count == 1
    assert state is not None
    assert state.calls == 1


@pytest.mark.asyncio
async def test_with_retry_policy_router_fallback_runs_after_every_candidate_fails(
    emissary_http: respx.MockRouter,
) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=True)) == "opus"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.call_count == 1
    assert state is not None
    assert state.calls == 3


@pytest.mark.asyncio
async def test_weighted_failover_hop_serves_the_next_candidate(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))
    router: Final = litellm.Router(
        model_list=[*targets(), marker()], fallbacks=[{ROUTER: ["claude-opus"]}], enable_weighted_failover=True
    )

    assert await served(router) == "sonnet"
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_emissary_down_serves_default(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).mock(side_effect=httpx.ConnectError("down"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=False)) == "opus"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.called
    assert state is not None
    assert state.fallback_reason == "connection_error"
    assert [pick.model_group for pick in state.picks] == ["claude-opus"]


def test_self_routing_marker_is_rejected() -> None:
    to_itself: Final = ({"label": "self", "model_group": ROUTER}, {"label": "opus", "model_group": "claude-opus"})

    with pytest.raises(ValueError, match="Emissary cannot route to itself"):
        litellm.Router(model_list=[*targets(), marker(to_itself)])
    tolerant: Final = litellm.Router(model_list=[*targets(), marker(to_itself)], ignore_invalid_deployments=True)

    assert tolerant.registry().plugins("emissary") == {}
    assert ROUTER not in tolerant.get_model_names()


def test_model_list_rebuild_reregisters() -> None:
    router: Final = llm_router(retry_policy=False)
    assert list(router.registry().plugins("emissary")) == [ROUTER]

    router.set_model_list(targets())

    assert router.registry().plugins("emissary") == {}


@pytest.mark.asyncio
async def test_key_never_reaches_logs_or_metadata(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("sonnet", "opus"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=False, api_key=LEAK_MARKER)) == "sonnet"
    logged: Final = await capture.next_event()
    metadata: Final = logged_params(logged)["metadata"]
    standard: Final = logged["standard_logging_object"]
    assert isinstance(standard, dict)
    decision: Final = standard["metadata"]["routing_decision"]
    sent: Final = route.calls.last.request

    assert decision["router_type"] == "emissary"
    assert LEAK_MARKER not in json.dumps(metadata, default=str)
    assert LEAK_MARKER not in json.dumps(decision, default=str)
    assert sent.headers["authorization"] == f"Bearer {LEAK_MARKER}"
    assert LEAK_MARKER not in sent.content.decode()
    assert all(LEAK_MARKER not in value for name, value in sent.headers.items() if name != "authorization")


@pytest.mark.asyncio
async def test_proxy_request_is_routed_without_litellm_internals(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("sonnet", "opus"))
    data: Final = await proxy_data()

    response: Final = await llm_router(retry_policy=False).acompletion(**data)
    sent: Final = route.calls.last.request
    wire: Final = sent.content.decode() + json.dumps(list(sent.headers.items()))

    assert response.choices[0].message.content == "sonnet"  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response
    assert route.call_count == 1
    assert json.loads(sent.content)["body"] == {"model": ROUTER, "messages": MESSAGES}
    assert [leak for leak in (IDENTITY_MARKER, *CLIENT_HEADER_MARKERS.values()) if leak in wire] == []


@pytest.mark.asyncio
async def test_sdk_message_objects_are_routed(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("sonnet", "opus"))
    messages: Final = [*MESSAGES, litellm.Message(role="assistant", content="On it"), {"role": "user", "content": "Go"}]

    response: Final = await llm_router(retry_policy=False).acompletion(model=ROUTER, messages=messages)

    assert response.choices[0].message.content == "sonnet"  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response
    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["body"]["messages"][1]["content"] == "On it"


@pytest.mark.asyncio
async def test_proxy_failure_hook_reports_against_the_proxy_request(emissary_http: respx.MockRouter) -> None:
    _ = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku"))
    usage: Final = emissary_http.post(EMISSARY_USAGE).respond(202)
    router: Final = litellm.Router(model_list=[*targets(), marker()])
    data: Final = await proxy_data()

    with pytest.raises(litellm.InternalServerError) as failed:
        await router.acompletion(**data)
    await own_reporter(router).async_post_call_failure_hook(data, failed.value, UserAPIKeyAuth())

    assert await eventually(lambda: usage.called)
    assert json.loads(usage.calls.last.request.content) == {"model": "haiku", "usage": {}, "status": 500}


@pytest.mark.asyncio
async def test_streaming_success_reports_once_with_final_usage(emissary_http: respx.MockRouter) -> None:
    _ = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("sonnet", "opus"))
    usage: Final = emissary_http.post(EMISSARY_USAGE).respond(202)

    stream: Final = await llm_router(retry_policy=False).acompletion(model=ROUTER, messages=MESSAGES, stream=True)
    chunks: Final = [chunk async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues]  # a streaming response

    assert chunks
    assert await eventually(lambda: usage.called)
    await asyncio.sleep(USAGE_SETTLE_SECONDS)
    report: Final = json.loads(usage.calls.last.request.content)
    assert usage.call_count == 1
    assert report["model"] == "sonnet"
    assert report["status"] == 200
    assert report["usage"]["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_router_fallback_reports_the_group_that_served(emissary_http: respx.MockRouter) -> None:
    _ = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet"))
    usage: Final = emissary_http.post(EMISSARY_USAGE).respond(202)

    assert await served(llm_router(retry_policy=False)) == "opus"
    assert await eventually(lambda: usage.called)
    await asyncio.sleep(USAGE_SETTLE_SECONDS)
    assert usage.call_count == 1
    assert json.loads(usage.calls.last.request.content)["model"] == "opus"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("callback_logs_messages", "request_params", "reason_logged"),
    [(True, {}, True), (True, {"turn_off_message_logging": True}, False), (False, {}, False)],
    ids=["logging-on", "request-off", "callback-off"],
)
async def test_stored_reason_reaches_callbacks_only_with_message_logging_on(
    callback_logs_messages: bool,
    request_params: dict[str, bool],
    reason_logged: bool,
    emissary_http: respx.MockRouter,
) -> None:
    answer: Final = {**ranked("sonnet"), "reason": REASON_MARKER}
    _ = emissary_http.post(EMISSARY_ROUTE).respond(200, json=answer)
    usage: Final = emissary_http.post(EMISSARY_USAGE).respond(202)
    capture: Final = captured(callback_logs_messages)

    _ = await llm_router(retry_policy=False).acompletion(model=ROUTER, messages=MESSAGES, **request_params)
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert state is not None
    assert state.decision_id == "d1"
    assert state.reason == (REASON_MARKER if reason_logged else None)
    assert await eventually(lambda: usage.call_count == 1)


def test_reporters_follow_router_lifecycle() -> None:
    router: Final = llm_router(retry_policy=False)
    assert len(strategy_keys(router)) == 1
    assert usage_reporter_keys() == strategy_keys(router)

    router.set_model_list([])
    assert usage_reporter_keys() == []

    retired: Final = llm_router(retry_policy=False)
    assert len(usage_reporter_keys()) == 1
    retired.retire()
    assert usage_reporter_keys() == []


def test_deleting_the_marker_drops_its_reporter() -> None:
    router: Final = litellm.Router(model_list=[*targets(), {**marker(), "model_info": {"id": "emissary-marker"}}])
    assert len(usage_reporter_keys()) == 1

    assert router.apply(ChangeSet(delete=["emissary-marker"])).deleted != [None]
    assert usage_reporter_keys() == []


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_same_named_strategies_report_through_their_own_connection(emissary_http: respx.MockRouter) -> None:
    route_a, usage_a = emissary_at(emissary_http, "a")
    route_b, usage_b = emissary_at(emissary_http, "b")
    router: Final = litellm.Router(
        model_list=[
            *targets(),
            marker(api_base="https://a.test", tags=("a",)),
            marker(api_base="https://b.test", tags=("b",)),
        ]
    )
    assert len(strategy_keys(router)) == 2
    assert sorted(usage_reporter_keys()) == sorted(strategy_keys(router))

    response: Final = await router.acompletion(model=ROUTER, messages=MESSAGES, metadata={"tags": ["b"]})

    assert response.choices[0].message.content == "sonnet"  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response
    assert await eventually(lambda: usage_b.called)
    await asyncio.sleep(USAGE_SETTLE_SECONDS)
    assert (route_a.call_count, route_b.call_count) == (0, 1)
    assert (usage_a.call_count, usage_b.call_count) == (0, 1)
    assert usage_b.calls.last.request.url.path == "/v1/route/d-b/usage"


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_each_router_keeps_reporting_after_a_same_named_router_retires(emissary_http: respx.MockRouter) -> None:
    _, usage_a = emissary_at(emissary_http, "a")
    _, usage_b = emissary_at(emissary_http, "b")
    first: Final = litellm.Router(model_list=[*targets(), marker(api_base="https://a.test")])
    second: Final = litellm.Router(model_list=[*targets(), marker(api_base="https://b.test")])
    assert sorted(usage_reporter_keys()) == sorted(strategy_keys(first, second))

    assert await served(first) == "sonnet"
    assert await served(second) == "sonnet"
    assert await eventually(lambda: usage_a.call_count == 1 and usage_b.call_count == 1)

    first.retire()
    assert usage_reporter_keys() == strategy_keys(second)
    assert await served(second) == "sonnet"

    assert await eventually(lambda: usage_b.call_count == 2)
    await asyncio.sleep(USAGE_SETTLE_SECONDS)
    assert usage_a.call_count == 1
    assert {call.request.url.path for call in usage_b.calls} == {"/v1/route/d-b/usage"}
