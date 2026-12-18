import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.tripo_passthrough_logging_handler import (
    TripoPassthroughLoggingHandler,
    poll_tripo_task,
    submitted_tripo_task,
    tripo_cost_per_credit,
    tripo_task_cost,
)
from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.passthrough_endpoints.pass_through_endpoints import PassthroughStandardLoggingPayload
from litellm.types.passthrough_endpoints.tripo import TRIPO_COST_MAP_KEY, TripoTaskData, tripo_region_from_url
from litellm.types.utils import StandardLoggingPayload

GLOBAL_SUBMISSION_URL: Final = "https://openapi.tripo3d.ai/v3/generation/text-to-model"
CN_SUBMISSION_URL: Final = "https://openapi.tripo3d.com/v3/generation/text-to-model"


async def _no_wait(_: float) -> None:
    return None


def _client(upstream: Callable[[httpx.Request], httpx.Response]) -> Callable[[], AsyncHTTPHandler]:
    return lambda: AsyncHTTPHandler(transport=httpx.MockTransport(upstream))


def _router_with(*deployments: dict[str, object]) -> PassthroughEndpointRouter:
    llm_router: Final = litellm.Router(model_list=list(deployments))
    return PassthroughEndpointRouter(llm_router_getter=lambda: llm_router)


def _tripo_deployment(model_id: str, api_base: str, **pricing: float) -> dict[str, object]:
    return {
        "model_name": f"tripo-{model_id}",
        "litellm_params": {
            "model": "tripo/task",
            "api_key": "test-key",
            "api_base": api_base,
            "use_in_pass_through": True,
            **pricing,
        },
        "model_info": {"id": model_id},
    }


def _task_response(request: httpx.Request, status: str, credits: int) -> httpx.Response:
    task_id: Final = request.url.path.removeprefix("/v3/tasks/")
    return httpx.Response(
        200,
        json={"code": 0, "data": {"task_id": task_id, "status": status, "credits_consumed": credits}},
        request=request,
    )


def _call_log(call_id: str, callbacks: list[CustomLogger] | None = None) -> Logging:
    return Logging(
        model=TRIPO_COST_MAP_KEY,
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=callbacks,
    )


def _submission(url: str) -> httpx.Response:
    return httpx.Response(200, request=httpx.Request("POST", url, headers={"Authorization": "Bearer upstream-key"}))


def test_tripo_model_info_uses_3d_generation_mode() -> None:
    assert litellm.get_model_info(TRIPO_COST_MAP_KEY, custom_llm_provider="tripo")["mode"] == "3d_generation"


def test_tripo_region_follows_the_submission_domain() -> None:
    assert tripo_region_from_url("https://openapi.tripo3d.ai/v3") == "global"
    assert tripo_region_from_url("https://openapi.tripo3d.com/v3") == "cn"
    assert tripo_region_from_url("https://tripo-gateway.example.internal/v3") == "global"


def test_tripo_task_cost_multiplies_consumed_credits_by_the_price() -> None:
    task: Final = TripoTaskData(task_id="task-1", credits_consumed=100)
    assert tripo_task_cost(task, 0.03) == pytest.approx(3.0)
    assert tripo_task_cost(task, None) is None
    assert tripo_task_cost(TripoTaskData(task_id="task-1"), 0.03) is None


def test_submitted_tripo_task_requires_a_task_id() -> None:
    assert submitted_tripo_task({"code": 0, "data": {"status": "running"}}) is None
    assert submitted_tripo_task({"code": 0, "data": {"task_id": "task-1", "status": "running"}}) is not None


def test_price_falls_back_to_the_cost_map_entry_without_a_deployment_override() -> None:
    cost_map_price: Final = litellm.get_model_info(TRIPO_COST_MAP_KEY)["output_cost_per_billable_unit"]
    router: Final = _router_with(_tripo_deployment("plain-global", "https://openapi.tripo3d.ai/v3"))

    assert cost_map_price is not None
    assert tripo_cost_per_credit(httpx.URL(GLOBAL_SUBMISSION_URL), router) == cost_map_price
    assert tripo_cost_per_credit(httpx.URL(GLOBAL_SUBMISSION_URL), _router_with()) == cost_map_price


def test_price_uses_the_override_on_the_deployment_serving_that_region() -> None:
    router: Final = _router_with(
        _tripo_deployment("priced-cn", "https://openapi.tripo3d.com/v3", output_cost_per_billable_unit=0.07),
        _tripo_deployment("priced-global", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05),
    )

    assert tripo_cost_per_credit(httpx.URL(CN_SUBMISSION_URL), router) == 0.07
    assert tripo_cost_per_credit(httpx.URL(GLOBAL_SUBMISSION_URL), router) == 0.05


@pytest.mark.asyncio
async def test_poll_uses_the_submission_domain_and_stops_on_terminal_status() -> None:
    requests: Final[list[httpx.Request]] = []  # mutable-ok: records upstream calls

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"code": 0, "data": {"task_id": "task/1", "status": "success", "credits_consumed": 100}},
            request=request,
        )

    task: Final = await poll_tripo_task(
        httpx.URL(CN_SUBMISSION_URL), "Bearer cn-key", "task/1", _client(upstream)(), sleep=_no_wait
    )

    assert task is not None
    assert task.credits_consumed == 100
    assert [str(request.url) for request in requests] == ["https://openapi.tripo3d.com/v3/tasks/task%2F1"]
    assert requests[0].headers["authorization"] == "Bearer cn-key"


@pytest.mark.asyncio
async def test_poll_survives_transient_failures_before_the_terminal_status() -> None:
    replies: Final = iter(
        (
            lambda request: httpx.Response(503, request=request),
            lambda request: httpx.Response(200, content=b"not json", request=request),
            lambda request: httpx.Response(200, json={"code": 2001, "message": "busy"}, request=request),
            lambda request: _task_response(request, "running", 5),
            lambda request: httpx.Response(502, request=request),
            lambda request: _task_response(request, "success", 30),
        )
    )

    task: Final = await poll_tripo_task(
        httpx.URL(GLOBAL_SUBMISSION_URL),
        "Bearer key",
        "flaky-task",
        _client(lambda request: next(replies)(request))(),
        sleep=_no_wait,
        max_consecutive_failures=4,
    )

    assert task is not None
    assert task.status == "success"
    assert task.credits_consumed == 30


@pytest.mark.asyncio
async def test_poll_backs_off_during_an_outage_and_resets_after_a_reply() -> None:
    waits: Final[list[float]] = []  # mutable-ok: records the poll intervals
    replies: Final = iter(
        (
            *(lambda request: httpx.Response(503, request=request) for _ in range(4)),
            lambda request: _task_response(request, "running", 5),
            lambda request: _task_response(request, "success", 30),
        )
    )

    async def record(seconds: float) -> None:
        waits.append(seconds)

    task: Final = await poll_tripo_task(
        httpx.URL(GLOBAL_SUBMISSION_URL),
        "Bearer key",
        "outage-task",
        _client(lambda request: next(replies)(request))(),
        sleep=record,
    )

    assert task is not None
    assert task.status == "success"
    assert waits == [20.0, 40.0, 60.0, 60.0, 10.0]


@pytest.mark.asyncio
async def test_poll_gives_up_after_consecutive_failures() -> None:
    calls: Final[list[int]] = []  # mutable-ok: counts upstream calls

    def upstream(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, request=request)

    task: Final = await poll_tripo_task(
        httpx.URL(GLOBAL_SUBMISSION_URL),
        "Bearer key",
        "dead-task",
        _client(upstream)(),
        sleep=_no_wait,
        max_attempts=50,
        max_consecutive_failures=4,
    )

    assert task is None
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_running_task_with_credits_does_not_produce_a_final_cost() -> None:
    task: Final = await poll_tripo_task(
        httpx.URL(CN_SUBMISSION_URL),
        "Bearer test-key",
        "running-task",
        _client(lambda request: _task_response(request, "running", 20))(),
        sleep=_no_wait,
        max_attempts=2,
    )
    assert task is None
    assert tripo_task_cost(task, 0.01) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "submission_url,expected_cost",
    [(CN_SUBMISSION_URL, 20 * 0.07), (GLOBAL_SUBMISSION_URL, 20 * 0.05)],
)
async def test_completed_task_bills_the_deployment_price_through_success_callbacks(
    submission_url: str, expected_cost: float
) -> None:
    observed: Final[asyncio.Future[StandardLoggingPayload]] = asyncio.get_running_loop().create_future()

    class Observer(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            observed.set_result(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    states: Final = iter((("queued", 0), ("running", 15), ("success", 20)))

    def upstream(request: httpx.Request) -> httpx.Response:
        assert not observed.done()
        status, credits = next(states)
        return _task_response(request, status, credits)

    logging: Final = _call_log("tripo-credit-test", [Observer()])
    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(upstream),
        sleep=_no_wait,
        credentials_router=_router_with(
            _tripo_deployment("priced-cn", "https://openapi.tripo3d.com/v3", output_cost_per_billable_unit=0.07),
            _tripo_deployment("priced-global", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05),
        ),
    )

    assert handler.schedule(
        _submission(submission_url),
        {"code": 0, "data": {"task_id": "completed-task"}},
        logging,
        datetime(2026, 1, 1),
        PassThroughEndpointLogging().handle_logging,
        {},
    )
    await asyncio.gather(*tuple(handler.pending))

    payload: Final = observed.result()
    assert payload["response_cost"] == pytest.approx(expected_cost)
    assert payload["status"] == "success"
    assert payload["response"] == {"response": {"task_id": "completed-task", "status": "success", "credits_consumed": 20}}
    assert payload["custom_llm_provider"] == "tripo"
    assert payload["model"] == TRIPO_COST_MAP_KEY
    assert logging.model_call_details["response_cost"] == pytest.approx(expected_cost)


@pytest.mark.asyncio
async def test_status_reads_and_failed_submissions_are_not_billed() -> None:
    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(lambda request: _task_response(request, "success", 20)),
        sleep=_no_wait,
        credentials_router=_router_with(),
    )

    async def unexpected_dispatch(**_: object) -> None:
        raise AssertionError("nothing should be billed")

    status_read: Final = httpx.Response(200, request=httpx.Request("GET", "https://openapi.tripo3d.ai/v3/tasks/t1"))
    rejected: Final = httpx.Response(
        400, request=httpx.Request("POST", GLOBAL_SUBMISSION_URL, headers={"Authorization": "Bearer key"})
    )
    task_body: Final = {"code": 0, "data": {"task_id": "t1", "status": "success", "credits_consumed": 20}}

    assert not handler.schedule(
        status_read, task_body, _call_log("read"), datetime(2026, 1, 1), unexpected_dispatch, {}
    )
    assert not handler.schedule(rejected, task_body, _call_log("rej"), datetime(2026, 1, 1), unexpected_dispatch, {})
    assert not handler.schedule(
        _submission(GLOBAL_SUBMISSION_URL),
        {"code": 1004, "message": "insufficient credits"},
        _call_log("err"),
        datetime(2026, 1, 1),
        unexpected_dispatch,
        {},
    )
    assert not handler.pending


@pytest.mark.asyncio
async def test_in_flight_polls_wait_together_then_both_bill() -> None:
    both_waiting: Final = asyncio.Event()
    release: Final = asyncio.Event()
    waiting: Final[list[str]] = []  # mutable-ok: records sleepers
    costs: Final[list[object]] = []  # mutable-ok: records billed costs
    polls: Final[dict[str, int]] = {}  # mutable-ok: counts polls per task

    async def wait_for_peer(_: float) -> None:
        waiting.append("asleep")
        if len(waiting) == 2:
            both_waiting.set()
        await release.wait()

    def upstream(request: httpx.Request) -> httpx.Response:
        task_id: Final = request.url.path.removeprefix("/v3/tasks/")
        polls[task_id] = polls.get(task_id, 0) + 1
        return _task_response(request, "queued" if polls[task_id] == 1 else "success", 20)

    async def record(**kwargs: object) -> None:
        costs.append(kwargs["response_cost"])

    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(upstream),
        sleep=wait_for_peer,
        credentials_router=_router_with(
            _tripo_deployment("priced-global", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05)
        ),
    )
    for task_id in ("task-a", "task-b"):
        assert handler.schedule(
            _submission(GLOBAL_SUBMISSION_URL),
            {"code": 0, "data": {"task_id": task_id}},
            _call_log(task_id),
            datetime(2026, 1, 1),
            record,
            {},
        )
    await asyncio.wait_for(both_waiting.wait(), timeout=5)
    release.set()
    pending: Final = tuple(handler.pending)
    await asyncio.gather(*pending)

    assert [task.exception() for task in pending] == [None, None]
    assert costs == [pytest.approx(1.0), pytest.approx(1.0)]


@pytest.mark.asyncio
async def test_task_is_billed_at_the_price_its_deployment_had_when_it_was_submitted() -> None:
    repriced: Final = asyncio.Event()
    billed: Final[asyncio.Future[object]] = asyncio.get_running_loop().create_future()
    at_submission: Final = litellm.Router(
        model_list=[
            _tripo_deployment("priced-at-submit", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05)
        ]
    )
    after_edit: Final = litellm.Router(
        model_list=[
            _tripo_deployment("priced-after-edit", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.09)
        ]
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        repriced.set()
        return _task_response(request, "success", 20)

    async def record(**kwargs: object) -> None:
        billed.set_result(kwargs["response_cost"])

    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(upstream),
        sleep=_no_wait,
        credentials_router=PassthroughEndpointRouter(
            llm_router_getter=lambda: after_edit if repriced.is_set() else at_submission
        ),
    )

    assert handler.schedule(
        _submission(GLOBAL_SUBMISSION_URL),
        {"code": 0, "data": {"task_id": "repriced-task"}},
        _call_log("repriced-task"),
        datetime(2026, 1, 1),
        record,
        {},
    )
    await asyncio.gather(*tuple(handler.pending))

    assert repriced.is_set()
    assert billed.result() == pytest.approx(20 * 0.05)


async def _no_slot(_: Logging) -> None:
    return None


def _logged_rows(rows: list[StandardLoggingPayload]) -> Callable[..., Awaitable[None]]:
    async def record(**kwargs: object) -> None:
        rows.append(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    return record


@pytest.mark.asyncio
@pytest.mark.parametrize("final_status", ["failed", "banned", "expired", "cancelled"])
async def test_task_that_does_not_succeed_is_logged_as_a_failure_with_its_consumed_credits(final_status: str) -> None:
    observed: Final[asyncio.Future[dict[str, object]]] = asyncio.get_running_loop().create_future()

    class Observer(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            observed.set_result(kwargs)

    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(lambda request: _task_response(request, final_status, 4)),
        sleep=_no_wait,
        credentials_router=_router_with(
            _tripo_deployment("priced-global", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05)
        ),
    )

    assert handler.schedule(
        _submission(GLOBAL_SUBMISSION_URL),
        {"code": 0, "data": {"task_id": "unfinished-task"}},
        _call_log("unfinished-task", [Observer()]),
        datetime(2026, 1, 1),
        PassThroughEndpointLogging().handle_logging,
        {"litellm_params": {"metadata": {"user_api_key_alias": "tripo-key"}}},
    )
    await asyncio.gather(*tuple(handler.pending))

    callback_kwargs: Final = observed.result()
    payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(callback_kwargs["standard_logging_object"])
    spend_row: Final = get_logging_payload(callback_kwargs, None, datetime(2026, 1, 1), datetime(2026, 1, 1))
    assert (payload["status"], payload["response_cost"]) == ("failure", pytest.approx(0.2))
    assert final_status in str(payload["error_str"])
    assert (spend_row["status"], spend_row["spend"]) == ("failure", pytest.approx(0.2))
    assert final_status in str(spend_row["metadata"])
    assert payload["metadata"]["user_api_key_alias"] == "tripo-key"


@pytest.mark.asyncio
async def test_task_whose_status_checks_keep_failing_is_logged_as_a_failure_with_unknown_cost() -> None:
    rows: Final[list[StandardLoggingPayload]] = []  # mutable-ok: records logged rows
    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(lambda request: httpx.Response(500, request=request)),
        sleep=_no_wait,
        credentials_router=_router_with(
            _tripo_deployment("priced-global", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05)
        ),
        release_request_slot=_no_slot,
    )

    await handler.handle_response(
        _submission(GLOBAL_SUBMISSION_URL),
        {"code": 0, "data": {"task_id": "unreachable-task"}},
        _call_log("unreachable-task"),
        datetime(2026, 1, 1),
        _logged_rows(rows),
        {},
    )
    await asyncio.gather(*tuple(handler.pending))

    assert [(row["status"], row["response_cost"]) for row in rows] == [("failure", 0.0)]
    assert "outcome unknown" in str(rows[0]["error_str"])


@pytest.mark.asyncio
async def test_request_slot_is_freed_when_tripo_answers_while_the_task_is_still_running() -> None:
    finished: Final = asyncio.Event()
    released: Final[list[str]] = []  # mutable-ok: records whose request slot was released
    rows: Final[list[StandardLoggingPayload]] = []  # mutable-ok: records logged rows

    async def release(logging_obj: Logging) -> None:
        released.append(logging_obj.litellm_call_id)

    async def wait_for_the_task(_: float) -> None:
        await finished.wait()

    handler: Final = TripoPassthroughLoggingHandler(
        client_getter=_client(
            lambda request: _task_response(request, "success" if finished.is_set() else "running", 20)
        ),
        sleep=wait_for_the_task,
        credentials_router=_router_with(
            _tripo_deployment("priced-global", "https://openapi.tripo3d.ai/v3", output_cost_per_billable_unit=0.05)
        ),
        release_request_slot=release,
    )
    status_read: Final = {"code": 0, "data": {"task_id": "slow-task", "status": "running"}}

    await handler.handle_response(
        httpx.Response(200, json=status_read, request=httpx.Request("GET", "https://openapi.tripo3d.ai/v3/tasks/t1")),
        status_read,
        _call_log("status-read"),
        datetime(2026, 1, 1),
        _logged_rows(rows),
        {},
    )
    await handler.handle_response(
        _submission(GLOBAL_SUBMISSION_URL),
        {"code": 0, "data": {"task_id": "slow-task"}},
        _call_log("slow-task"),
        datetime(2026, 1, 1),
        _logged_rows(rows),
        {},
    )

    assert released == ["status-read", "slow-task"]
    assert handler.pending and not rows
    finished.set()
    await asyncio.gather(*tuple(handler.pending))
    assert [(row["status"], row["response_cost"]) for row in rows] == [("success", pytest.approx(20 * 0.05))]


@pytest.mark.asyncio
async def test_tripo_posts_that_start_no_task_log_a_free_row_and_status_reads_log_none() -> None:
    rows: Final[list[StandardLoggingPayload]] = []  # mutable-ok: records logged rows
    logging_handler: Final = PassThroughEndpointLogging(log_dispatch=_logged_rows(rows))
    calls: Final = (
        ("POST", "https://openapi.tripo3d.ai/v3/files", {"code": 0, "data": {"file_token": "file-1"}}),
        ("POST", "https://openapi.tripo3d.com/v3/tasks/list", {"code": 0, "data": {"tasks": []}}),
        ("GET", "https://openapi.tripo3d.ai/v3/tasks/t1", {"code": 0, "data": {"task_id": "t1", "status": "running"}}),
    )

    for method, url, body in calls:
        await logging_handler.pass_through_async_success_handler(
            httpx_response=httpx.Response(200, json=body, request=httpx.Request(method, url)),
            response_body=body,
            logging_obj=_call_log(f"{method}-{url}"),
            url_route=url,
            result="",
            start_time=datetime(2026, 1, 1),
            end_time=datetime(2026, 1, 1),
            cache_hit=False,
            request_body={},
            passthrough_logging_payload=PassthroughStandardLoggingPayload(url=url, request_method=method),
            custom_llm_provider="tripo",
        )

    assert [(row["model"], row["response_cost"], row["status"]) for row in rows] == [
        (TRIPO_COST_MAP_KEY, 0.0, "success"),
        (TRIPO_COST_MAP_KEY, 0.0, "success"),
    ]
    assert not logging_handler.tripo_handler.pending
