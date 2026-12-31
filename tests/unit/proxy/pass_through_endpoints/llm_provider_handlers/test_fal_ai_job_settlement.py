from typing import Final

import httpx
import pytest

import litellm
from litellm.proxy.pass_through_endpoints.background_response_polling import (
    BackgroundResponsePollRequest,
    Fetched,
    FetchOutcome,
    RetryLater,
    StopPolling,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.fal_ai_job_settlement import (
    FalAIJobFetch,
    fal_ai_job_result_read,
    fal_ai_job_submitted,
)

_MODEL: Final = "synthetic/polled-3d/text-to-3d"
_JOB_URL: Final = "https://queue.fal.run/synthetic/polled-3d/requests/req-1"


@pytest.fixture(autouse=True)
def _unit_priced_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAL_AI_QUEUE_API_BASE", raising=False)
    monkeypatch.setitem(
        litellm.model_cost,
        f"fal_ai/{_MODEL}",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_billable_unit": 0.03},
    )


@pytest.mark.parametrize(
    ("method", "path", "body", "tracked"),
    [
        ("POST", _MODEL, {"request_id": "req-1"}, True),
        ("GET", _MODEL, {"request_id": "req-1"}, False),
        ("POST", _MODEL, {}, False),
        ("POST", _MODEL, None, False),
        ("POST", _MODEL, {"request_id": "../req-1"}, False),
        ("POST", "synthetic/polled-3d/requests/req-1/cancel", {"request_id": "req-1"}, False),
        ("POST", "fal-ai/trellis-2", {"request_id": "req-1"}, False),
    ],
)
def test_only_a_unit_priced_submit_that_returns_a_request_id_is_tracked_for_settlement(
    method: str, path: str, body: dict[str, object] | None, tracked: bool
) -> None:
    submitted: Final = fal_ai_job_submitted(httpx.Request(method, f"https://queue.fal.run/{path}"), body)
    assert submitted == (
        (_MODEL, "req-1", httpx.URL("https://queue.fal.run/synthetic/polled-3d/requests")) if tracked else None
    )


def test_a_unit_priced_submit_whose_path_only_resembles_a_job_url_is_tracked_for_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "synthetic/polled-3d/requests/x/text-to-3d"
    monkeypatch.setitem(litellm.model_cost, f"fal_ai/{model}", litellm.model_cost[f"fal_ai/{_MODEL}"])
    submitted: Final = fal_ai_job_submitted(
        httpx.Request("POST", f"https://queue.fal.run/{model}"), {"request_id": "req-1"}
    )
    assert submitted == (model, "req-1", httpx.URL("https://queue.fal.run/synthetic/polled-3d/requests"))


@pytest.mark.parametrize(
    ("path", "settled_request_id"),
    [
        ("synthetic/polled-3d/requests/req-1", "req-1"),
        ("workflows/synthetic/polled-3d/requests/req-1", "req-1"),
        ("synthetic/polled-3d/requests/req-1/status", None),
        ("synthetic/polled-3d/text-to-3d/requests/req-1", None),
        ("synthetic/polled-3d/requests/req-1%2Fstatus", None),
        ("synthetic/polled-3d/requests/req%2D1", None),
    ],
)
def test_only_a_read_of_the_exact_result_url_settles_a_job(path: str, settled_request_id: str | None) -> None:
    request: Final = httpx.Request("GET", f"https://queue.fal.run/{path}")
    read: Final = fal_ai_job_result_read(httpx.Response(200, headers={"x-fal-billable-units": "20"}, request=request))
    assert (None if read is None else read[0]) == settled_request_id


async def _fetch(status: httpx.Response, result: httpx.Response) -> tuple[FetchOutcome, list[str]]:
    seen: Final[list[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Key synthetic"
        seen.append(request.url.path)
        return status if request.url.path.endswith("/status") else result

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        outcome: Final = await FalAIJobFetch(client=lambda: client)(
            BackgroundResponsePollRequest(url=httpx.URL(_JOB_URL), headers=(("Authorization", "Key synthetic"),))
        )
    return outcome, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["IN_QUEUE", "IN_PROGRESS"])
async def test_a_running_job_keeps_polling_without_reading_its_result(status: str) -> None:
    outcome, seen = await _fetch(httpx.Response(200, json={"status": status}), httpx.Response(500))
    assert outcome == Fetched(body={"status": "in_progress"})
    assert seen == ["/synthetic/polled-3d/requests/req-1/status"]


@pytest.mark.asyncio
async def test_a_completed_job_reports_the_units_on_its_result() -> None:
    result: Final = httpx.Response(200, json={}, headers={"x-fal-billable-units": "1.5"})
    outcome, seen = await _fetch(httpx.Response(200, json={"status": "COMPLETED"}), result)
    assert outcome == Fetched(body={"status": "COMPLETED", "x-fal-billable-units": "1.5"})
    assert seen == ["/synthetic/polled-3d/requests/req-1/status", "/synthetic/polled-3d/requests/req-1"]


@pytest.mark.asyncio
async def test_a_transient_fal_failure_is_retried_and_a_rejected_poll_stops() -> None:
    completed: Final = httpx.Response(200, json={"status": "COMPLETED"})
    assert isinstance((await _fetch(httpx.Response(503), completed))[0], RetryLater)
    assert isinstance((await _fetch(completed, httpx.Response(429)))[0], RetryLater)
    assert isinstance((await _fetch(httpx.Response(200, content=b"not json"), completed))[0], RetryLater)
    assert (await _fetch(httpx.Response(404), completed))[0] == StopPolling(status_code=404)


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [401, 403, 404, 422])
async def test_a_refused_result_read_leaves_the_job_unsettled(refused: int) -> None:
    outcome, _ = await _fetch(httpx.Response(200, json={"status": "COMPLETED"}), httpx.Response(refused))
    assert outcome == StopPolling(status_code=refused)


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"x-fal-billable-units": "many"}, {"x-fal-billable-units": "-1"}])
async def test_a_result_without_priceable_units_leaves_the_job_unsettled(headers: dict[str, str]) -> None:
    result: Final = httpx.Response(200, json={}, headers=headers)
    outcome, _ = await _fetch(httpx.Response(200, json={"status": "COMPLETED"}), result)
    assert outcome == StopPolling(status_code=200)
