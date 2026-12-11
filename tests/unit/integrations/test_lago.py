import asyncio
import json
from datetime import datetime, timezone
from typing import Final
from uuid import UUID

import httpx
import pytest

import litellm
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.lago import LagoLogger
from litellm.integrations.openmeter import OpenMeterLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.utils import ModelResponse, Usage

CALL_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def lago_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAGO_API_KEY", "lago-key")
    monkeypatch.setenv("LAGO_API_BASE", "https://lago.example")
    monkeypatch.setenv("LAGO_API_EVENT_CODE", "llm-usage")
    monkeypatch.delenv("LAGO_API_CHARGE_BY", raising=False)


def test_lago_event_bills_the_response_token_usage_to_the_end_user(lago_env: None) -> None:
    sent: Final[list[httpx.Request]] = []

    def lago(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    logger: Final = LagoLogger()
    logger.sync_http_handler = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(lago)))
    response: Final = ModelResponse(model="gpt-4o", usage=Usage(prompt_tokens=12, completion_tokens=5, total_tokens=17))

    logger.log_success_event(
        kwargs={
            "model": "gpt-4o",
            "response_cost": 0.002,
            "litellm_params": {"metadata": {}, "proxy_server_request": {"body": {"user": "end-user-1"}}},
        },
        response_obj=response,
        start_time=CALL_TIME,
        end_time=CALL_TIME,
    )

    assert [str(request.url) for request in sent] == ["https://lago.example/api/v1/events"]
    event: Final = json.loads(sent[0].content)["event"]
    assert event["external_subscription_id"] == "end-user-1"
    assert event["code"] == "llm-usage"
    assert event["properties"] == {
        "model": "gpt-4o",
        "response_cost": 0.002,
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail_refusal", "cost", "guardrail_fee", "expected"),
    (
        pytest.param(True, 0.002, 0.0, True, id="billed-refusal"),
        pytest.param(True, 0.002, 0.0003, True, id="billed-refusal-with-guardrail-fee"),
        pytest.param(True, 0.0, 0.0, False, id="unbilled-refusal"),
        pytest.param(True, 0.0, 0.0003, False, id="refusal-with-guardrail-fee-only"),
        pytest.param(False, 0.002, 0.0, False, id="billed-non-guardrail-failure"),
    ),
)
async def test_stream_failure_only_meters_usage_billed_on_a_refusal(
    lago_env: None,
    monkeypatch: pytest.MonkeyPatch,
    guardrail_refusal: bool,
    cost: float,
    guardrail_fee: float,
    expected: bool,
) -> None:
    monkeypatch.setenv("OPENMETER_API_KEY", "openmeter-key")
    monkeypatch.setenv("OPENMETER_API_ENDPOINT", "https://openmeter.example")
    monkeypatch.setenv("OPENMETER_TRUST_REQUEST_USER", "true")
    sent: Final[list[httpx.Request]] = []
    release_sinks: Final = asyncio.Event()

    async def receive(request: httpx.Request) -> httpx.Response:
        await release_sinks.wait()
        sent.append(request)
        return httpx.Response(200, json={})

    lago: Final = LagoLogger()
    openmeter: Final = OpenMeterLogger()
    monkeypatch.setattr(litellm, "success_callback", [lago])
    monkeypatch.setattr(litellm, "_async_success_callback", [lago, openmeter])
    monkeypatch.setattr(litellm, "_async_failure_callback", [openmeter])
    request: Final = Logging(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "test"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=CALL_TIME,
        litellm_call_id="call-refused",
        function_id="test",
    )
    request.model_call_details.update(
        {
            "model": "claude-haiku-5-5",
            "litellm_params": {
                "metadata": {
                    "standard_logging_guardrail_information": [
                        {"guardrail_name": "output-policy", "guardrail_cost": guardrail_fee}
                    ],
                },
                "proxy_server_request": {"body": {"user": "end-user-1"}},
            },
            "user": "end-user-1",
            "litellm_call_id": "call-refused",
        }
    )
    request.refuse_stream_success()
    monkeypatch.setattr(request, "dynamic_success_callbacks", [{"invalid": "selector"}])
    monkeypatch.setattr(request, "dynamic_async_success_callbacks", [{"invalid": "selector"}])
    request.model_call_details["stream_guardrail_refused"] = guardrail_refusal
    request.record_partial_usage_for_failure(Usage(prompt_tokens=12, completion_tokens=5, total_tokens=17), cost)
    error: Final = GuardrailRaisedException("blocked") if guardrail_refusal else RuntimeError("stream ended")

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
        lago.async_http_handler = AsyncHTTPHandler(client=client)
        openmeter.async_http_handler = AsyncHTTPHandler(client=client)
        try:
            await asyncio.wait_for(request.async_failure_handler(error, "", CALL_TIME, CALL_TIME), timeout=3)
        finally:
            release_sinks.set()
            await GLOBAL_LOGGING_WORKER.flush()

    if not expected:
        assert sent == []
        return

    bodies: Final = {http_request.url.host: json.loads(http_request.content) for http_request in sent}
    assert len(sent) == 2
    assert set(bodies) == {"lago.example", "openmeter.example"}
    usage: Final = {"model": "claude-haiku-5-5", "prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
    lago_event: Final = bodies["lago.example"]["event"]
    assert lago_event["external_subscription_id"] == "end-user-1"
    assert lago_event["properties"] == {**usage, "response_cost": pytest.approx(cost + guardrail_fee)}
    openmeter_event: Final = bodies["openmeter.example"]
    assert UUID(openmeter_event["id"]).version == 4
    assert openmeter_event["subject"] == "end-user-1"
    assert openmeter_event["data"] == {**usage, "cost": pytest.approx(cost + guardrail_fee)}
    assert request.model_call_details["standard_logging_object"]["response_cost"] == pytest.approx(cost + guardrail_fee)


@pytest.mark.asyncio
@pytest.mark.parametrize("logger_cls", [LagoLogger, OpenMeterLogger])
async def test_billed_refusal_delivery_uses_usage_at_enqueue_time(
    lago_env: None, monkeypatch: pytest.MonkeyPatch, logger_cls: type[LagoLogger] | type[OpenMeterLogger]
) -> None:
    monkeypatch.setenv("OPENMETER_API_KEY", "openmeter-key")
    monkeypatch.setenv("OPENMETER_API_ENDPOINT", "https://openmeter.example")
    requests: Final[list[httpx.Request]] = []

    def receive(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    logger: Final = logger_cls()
    usage: Final = Usage(prompt_tokens=12, completion_tokens=5, total_tokens=17)
    event: Final = logger.prepare_billed_stream_failure_event(
        {
            "model": "claude-haiku-5-5",
            "stream_guardrail_refused": True,
            "response_cost": 0.002,
            "combined_usage_object": usage,
            "litellm_params": {"metadata": {}, "proxy_server_request": {"body": {"user": "end-user-1"}}},
            "user": "end-user-1",
        }
    )
    assert event is not None
    usage.total_tokens = 30
    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
        logger.async_http_handler = AsyncHTTPHandler(client=client)
        await event

    (request,) = requests
    body: Final = json.loads(request.content)
    tokens: Final = (
        body["event"]["properties"]["total_tokens"] if logger_cls is LagoLogger else body["data"]["total_tokens"]
    )
    assert tokens == 17
