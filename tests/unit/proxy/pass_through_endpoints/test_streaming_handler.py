import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
from litellm.interactions.background_cost_polling import PollSchedule
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy.pass_through_endpoints.background_response_creator import PrismaBackgroundResponseCreatorStore
from litellm.proxy.pass_through_endpoints.background_response_polling import (
    BackgroundResponsePoller,
    BackgroundResponsePollRequest,
    FetchOutcome,
    StopPolling,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamContext,
    PassThroughStreamingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy._types import SpendLogsPayload
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType, PassthroughStandardLoggingPayload
from litellm.types.utils import ClaudeSubscriptionUsage

MODEL = "gemini-stream-pricing-probe"
PROMPT_TOKENS = 1000
COMPLETION_TOKENS = 1000
GEMINI_INPUT_RATE = 1e-07
GEMINI_OUTPUT_RATE = 4e-07
VERTEX_INPUT_RATE = 1.5e-07
VERTEX_OUTPUT_RATE = 6e-07
GEMINI_COST = PROMPT_TOKENS * GEMINI_INPUT_RATE + COMPLETION_TOKENS * GEMINI_OUTPUT_RATE
VERTEX_COST = PROMPT_TOKENS * VERTEX_INPUT_RATE + COMPLETION_TOKENS * VERTEX_OUTPUT_RATE


@pytest.fixture(autouse=True)
def divergent_rate_cards(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setitem(
        litellm.model_cost,
        f"gemini/{MODEL}",
        {
            "input_cost_per_token": GEMINI_INPUT_RATE,
            "output_cost_per_token": GEMINI_OUTPUT_RATE,
            "litellm_provider": "gemini",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"vertex_ai/{MODEL}",
        {
            "input_cost_per_token": VERTEX_INPUT_RATE,
            "output_cost_per_token": VERTEX_OUTPUT_RATE,
            "litellm_provider": "vertex_ai",
            "mode": "chat",
        },
    )
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ("/v1/messages", "/anthropic/v1/messages"))
@pytest.mark.parametrize("overage", (False, True, None))
async def test_oauth_stream_retains_billing_headers_through_reassembly_and_spend_logging(
    monkeypatch: pytest.MonkeyPatch, route: str, overage: bool | None
) -> None:
    model: Final = "claude-subscription-stream-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02, "litellm_provider": "anthropic", "mode": "chat"},
    )
    now: Final = datetime(2025, 1, 1)
    logger: Final = LiteLLMLoggingObj(
        model=model,
        messages=[],
        stream=True,
        call_type="anthropic_messages" if route == "/v1/messages" else "pass_through_endpoint",
        start_time=now,
        litellm_call_id="subscription",
        function_id="subscription",
    )
    logger.update_environment_variables(
        model=model,
        optional_params={},
        custom_llm_provider="anthropic",
        litellm_params={"litellm_metadata": {"used_client_oauth_token": True}},
    )
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_subscription",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "usage": {"input_tokens": 100, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 10}},
        {"type": "message_stop"},
    )
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()
    headers: Final = (
        {}
        if overage is None
        else {
            "anthropic-ratelimit-unified-status": "allowed",
            "anthropic-ratelimit-unified-overage-in-use": "true" if overage else "false",
        }
    )
    observed: Final[asyncio.Future[tuple[float | None, ClaudeSubscriptionUsage | None, SpendLogsPayload]]] = (
        asyncio.get_running_loop().create_future()
    )

    async def log_stream(
        *,
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: list[bytes],
        end_time: datetime,
    ) -> None:
        rebuilt, _ = PassThroughStreamingHandler._build_passthrough_logging_result(
            litellm_logging_obj=litellm_logging_obj,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
            request_body=request_body,
            endpoint_type=endpoint_type,
            start_time=now,
            raw_bytes=raw_bytes,
            end_time=now,
            model=model,
        )
        cost: Final = litellm_logging_obj.response_cost_calculator(rebuilt)
        details: Final = {**litellm_logging_obj.model_call_details, "response_cost": cost}
        standard: Final = get_standard_logging_object_payload(
            kwargs=details,
            init_response_obj=rebuilt,
            start_time=now,
            end_time=now,
            logging_obj=litellm_logging_obj,
            status="success",
        )
        assert standard is not None
        spend: Final = get_logging_payload(
            kwargs={**details, "standard_logging_object": standard},
            response_obj=rebuilt,
            start_time=now,
            end_time=now,
        )
        observed.set_result((cost, standard["metadata"].get("claude_subscription_usage"), spend))

    upstream: Final = httpx.Response(200, headers=headers, stream=httpx.ByteStream(body))
    forwarded: Final = tuple(
        [
            chunk
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=upstream,
                request_body={"model": model, "stream": True},
                litellm_logging_obj=logger,
                endpoint_type=EndpointType.ANTHROPIC,
                start_time=now,
                passthrough_success_handler_obj=PassThroughEndpointLogging(),
                url_route=route,
                route_streaming_logging=log_stream,
            )
        ]
    )
    await GLOBAL_LOGGING_WORKER.flush()
    cost, usage, spend = observed.result()
    expected_usage: Final = (
        None
        if overage is None
        else {
            "is_overage": overage,
            "status": "allowed",
            "overage_status": None,
        }
    )
    assert b"".join(forwarded) == body
    assert cost == pytest.approx(0.0 if overage is False else 100 * 0.01 + 10 * 0.02)
    assert usage == expected_usage
    assert json.loads(spend["metadata"])["claude_subscription_usage"] == expected_usage
    assert spend["spend"] == cost


def _chunks() -> list[str]:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "hi"}], "role": "model"},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": PROMPT_TOKENS,
            "candidatesTokenCount": COMPLETION_TOKENS,
            "totalTokenCount": PROMPT_TOKENS + COMPLETION_TOKENS,
        },
        "modelVersion": MODEL,
    }
    return [f"data: {json.dumps(payload)}"]


def _logging_obj() -> LiteLLMLoggingObj:
    logging_obj = MagicMock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {}
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.litellm_call_id = "test-call-id"
    return logging_obj


@pytest.mark.parametrize(
    "endpoint_type, expected_provider, expected_cost",
    [
        (EndpointType.GEMINI, "gemini", GEMINI_COST),
        (EndpointType.VERTEX_AI, "vertex_ai", VERTEX_COST),
    ],
)
def test_streaming_generate_content_bills_against_the_requested_provider(
    endpoint_type, expected_provider, expected_cost
):
    logging_obj = _logging_obj()

    _, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="/v1/generateContent",
        request_body={},
        endpoint_type=endpoint_type,
        start_time=datetime.now(),
        raw_bytes=[chunk.encode("utf-8") for chunk in _chunks()],
        end_time=datetime.now(),
        model=MODEL,
    )

    assert kwargs["response_cost"] == pytest.approx(expected_cost)
    assert logging_obj.model_call_details["custom_llm_provider"] == expected_provider


def test_vertex_generate_content_payload_prices_gemini_urls_at_gemini_rates():
    logging_obj = _logging_obj()

    result = VertexPassthroughLoggingHandler._handle_logging_vertex_collected_chunks(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:streamGenerateContent",
        request_body={},
        endpoint_type=EndpointType.VERTEX_AI,
        start_time=datetime.now(),
        all_chunks=_chunks(),
        model=MODEL,
        end_time=datetime.now(),
    )

    assert result["kwargs"]["response_cost"] == pytest.approx(GEMINI_COST)
    assert logging_obj.model_call_details["custom_llm_provider"] == "gemini"


def _interrupted_anthropic_stream(model: str, output_text: str) -> list[bytes]:
    def sse(event: str, data: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    message_start = {
        "type": "message_start",
        "message": {
            "id": "msg_interrupted",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 29, "output_tokens": 2},
        },
    }
    block_start = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": output_text}}
    return [
        sse("message_start", message_start),
        sse("content_block_start", block_start),
        sse("content_block_delta", delta),
    ]


@pytest.mark.asyncio
async def test_interrupted_anthropic_stream_recovers_output_tokens_off_the_event_loop(caplog):
    from unittest.mock import AsyncMock

    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        uncounted_text,
        warm_tokenizer,
    )

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")
    model = "claude-fable-5"
    warm_tokenizer(model)
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.get_router_model_id.return_value = None
    logging_obj.dispatch_success_handlers = AsyncMock()

    _, took, lags = await timed_with_loop_lags(
        lambda: PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route="/anthropic/v1/messages",
            request_body={"model": model, "stream": True},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            raw_bytes=_interrupted_anthropic_stream(model, uncounted_text()),
            end_time=datetime.now(),
            model=model,
        )
    )

    logging_obj.dispatch_success_handlers.assert_awaited_once()
    logged_usage = logging_obj.dispatch_success_handlers.await_args.kwargs["result"].usage
    assert logged_usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
async def test_failed_anthropic_stream_records_partial_usage_off_the_event_loop(caplog):
    from unittest.mock import AsyncMock

    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        uncounted_text,
        warm_tokenizer,
    )

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")
    model = "claude-fable-5"
    warm_tokenizer(model)
    logging_obj = _logging_obj()
    logging_obj.model_call_details = {"model": model, "stream": True}
    logging_obj.litellm_params = {}
    logging_obj.get_router_model_id.return_value = None
    logging_obj.attempt_scoped_copy.return_value = logging_obj
    logging_obj.dispatch_failure_handlers = AsyncMock()
    logging_obj.dispatch_attempt_failure_handlers = AsyncMock(side_effect=logging_obj.dispatch_failure_handlers)

    _, took, lags = await timed_with_loop_lags(
        lambda: PassThroughStreamingHandler.schedule_stream_failure_logging(
            litellm_logging_obj=logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            request_body={"model": model, "stream": True},
            raw_bytes=_interrupted_anthropic_stream(model, uncounted_text()),
            exception=RuntimeError("upstream closed the stream"),
        )
    )
    await GLOBAL_LOGGING_WORKER.flush()

    logging_obj.dispatch_failure_handlers.assert_awaited_once()
    partial_usage = logging_obj.record_partial_usage_for_failure.call_args.kwargs["usage"]
    assert partial_usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
async def test_interrupted_vertex_stream_bills_the_deployment_custom_price(monkeypatch: pytest.MonkeyPatch) -> None:
    deployment_id: Final = "vertex-custom-priced-deployment"
    custom_rates: Final = {"input_cost_per_token": 2e-09, "output_cost_per_token": 3e-09}
    monkeypatch.setitem(
        litellm.model_cost, deployment_id, {**custom_rates, "litellm_provider": "vertex_ai", "mode": "chat"}
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="interrupted-stream",
        function_id="interrupted-stream",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {"metadata": {"model_info": {"id": deployment_id, **custom_rates}}}
    url_route: Final = (
        f"https://aiplatform.googleapis.com/v1/projects/p/locations/us"
        f"/publishers/google/models/{MODEL}:streamGenerateContent?alt=sse"
    )

    await PassThroughStreamingHandler.schedule_stream_failure_logging(
        litellm_logging_obj=logging_obj,
        endpoint_type=EndpointType.VERTEX_AI,
        request_body={},
        raw_bytes=[chunk.encode("utf-8") for chunk in _chunks()],
        exception=RuntimeError("upstream closed the stream"),
        stream_context=PassThroughStreamContext(PassThroughEndpointLogging(), url_route, datetime.now()),
    )
    recorded: Final = logging_obj.model_call_details["response_cost"]
    await GLOBAL_LOGGING_WORKER.flush()

    assert recorded == pytest.approx(PROMPT_TOKENS * 2e-09 + COMPLETION_TOKENS * 3e-09)


RESPONSES_URL: Final = "https://api.openai.com/v1/responses"
BACKGROUND_RESPONSE_ID: Final = "resp_0b7f3c2a9d1e4f5a8b6c0d2e4f6a8b0c"
BACKGROUND_STREAM_REQUEST: Final = {
    "model": "gpt-5.4-mini",
    "input": "Write a haiku",
    "background": True,
    "stream": True,
}


def _background_response(status: str, usage: Mapping[str, int] | None) -> dict[str, object]:
    return {
        "id": BACKGROUND_RESPONSE_ID,
        "object": "response",
        "created_at": 1792269939,
        "status": status,
        "background": True,
        "model": "gpt-5.4-mini",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage,
    }


def _responses_event(event_type: str, sequence_number: int, response: Mapping[str, object]) -> bytes:
    event: Final = {"type": event_type, "sequence_number": sequence_number, "response": response}
    return f"event: {event_type}\ndata: {json.dumps(event)}\n\n".encode()


class _UpstreamStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self.chunks: Final = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk


class _CreatorRows:
    def __init__(self) -> None:
        self.rows: Final[dict[str, Mapping[str, object]]] = {}

    async def create(self, *, data: Mapping[str, object]) -> Mapping[str, object]:
        self.rows[str(data["response_id"])] = data
        return data

    async def update_many(self, *, data: Mapping[str, object], where: Mapping[str, str]) -> int:
        return int(where["response_id"] in self.rows)


class _FirstPoll:
    def __init__(self) -> None:
        self.request: Final[asyncio.Future[BackgroundResponsePollRequest]] = asyncio.get_running_loop().create_future()

    async def __call__(self, request: BackgroundResponsePollRequest) -> FetchOutcome:
        if not self.request.done():
            self.request.set_result(request)
        return StopPolling(status_code=404)


def _background_create_logging_obj(custom_llm_provider: str | None) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="0d4b7e19-6a2c-4f83-9e51-2c8a7f3b6d40",
        function_id="background-stream",
    )
    logging_obj.update_environment_variables(
        model="unknown",
        user="unknown",
        optional_params={},
        litellm_params={"metadata": {"user_api_key_team_id": "team-creator"}},
        call_type="pass_through_endpoint",
    )
    if custom_llm_provider is not None:
        logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    return logging_obj


async def _no_stream_end_logging(**kwargs: object) -> None:
    return None


async def _streamed_background_create(
    chunks: tuple[bytes, ...],
    creators: _CreatorRows,
    fetch: _FirstPoll,
    client_disconnects: bool,
    custom_llm_provider: str | None = "openai",
) -> None:
    passthrough_logging: Final = PassThroughEndpointLogging(
        background_response_creators=PrismaBackgroundResponseCreatorStore(table=lambda: creators, timeout_seconds=5),
        background_response_poller=BackgroundResponsePoller(
            fetch=fetch,
            schedule=PollSchedule(initial_interval_seconds=0.001, max_interval_seconds=0.001, timeout_seconds=5.0),
            database_configured=lambda: True,
        ),
    )
    create_request: Final = httpx.Request(
        "POST", RESPONSES_URL, headers={"authorization": "Bearer upstream-openai-key"}, json=BACKGROUND_STREAM_REQUEST
    )
    stream: Final = PassThroughStreamingHandler.chunk_processor(
        response=httpx.Response(200, request=create_request, stream=_UpstreamStream(chunks)),
        request_body=dict(BACKGROUND_STREAM_REQUEST),
        litellm_logging_obj=_background_create_logging_obj(custom_llm_provider),
        endpoint_type=EndpointType.OPENAI,
        start_time=datetime.now(),
        passthrough_success_handler_obj=passthrough_logging,
        url_route=RESPONSES_URL,
        route_streaming_logging=_no_stream_end_logging,
    )
    relayed: Final = [await stream.__anext__()] if client_disconnects else [chunk async for chunk in stream]
    if client_disconnects:
        await stream.aclose()
    assert relayed == list(chunks[: len(relayed)])
    await GLOBAL_LOGGING_WORKER.flush()


@pytest.mark.asyncio
async def test_a_streamed_background_create_the_client_leaves_early_records_its_creator_and_polls_it():
    creators: Final = _CreatorRows()
    fetch: Final = _FirstPoll()
    chunks: Final = (
        _responses_event("response.created", 0, _background_response("queued", None)),
        _responses_event("response.in_progress", 1, _background_response("in_progress", None)),
    )

    await _streamed_background_create(chunks, creators, fetch, client_disconnects=True)

    polled: Final = await asyncio.wait_for(fetch.request, timeout=5)
    assert set(creators.rows) == {BACKGROUND_RESPONSE_ID}
    assert polled.url == httpx.URL(f"{RESPONSES_URL}/{BACKGROUND_RESPONSE_ID}")
    assert ("authorization", "Bearer upstream-openai-key") in polled.headers


@pytest.mark.asyncio
async def test_a_streamed_background_create_through_a_configured_route_records_no_creator():
    creators: Final = _CreatorRows()
    fetch: Final = _FirstPoll()
    chunks: Final = (_responses_event("response.created", 0, _background_response("queued", None)),)

    await _streamed_background_create(chunks, creators, fetch, client_disconnects=True, custom_llm_provider=None)

    assert creators.rows == {}
    assert not fetch.request.done()


@pytest.mark.asyncio
async def test_a_streamed_background_create_that_ran_to_completion_records_no_creator():
    creators: Final = _CreatorRows()
    fetch: Final = _FirstPoll()
    usage: Final = {
        "input_tokens": 11,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 16,
    }
    chunks: Final = (
        _responses_event("response.created", 0, _background_response("queued", None)),
        _responses_event("response.completed", 1, _background_response("completed", usage)),
    )

    await _streamed_background_create(chunks, creators, fetch, client_disconnects=False)

    assert creators.rows == {}
    assert not fetch.request.done()


FAL_QUEUE_URL: Final = "https://queue.fal.run"
FAL_UNIT_PRICED_MODEL: Final = "synthetic/stream-flag-3d/text-to-3d"
FAL_FLAT_PRICED_MODEL: Final = "synthetic/stream-flag-image"
FAL_FLAT_PRICE: Final = 0.07
FAL_REQUEST_ID: Final = "fal-stream-flag-job"


@pytest.fixture
def fal_ai_stream_flag_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAL_AI_QUEUE_API_BASE", raising=False)
    monkeypatch.setitem(
        litellm.model_cost,
        f"fal_ai/{FAL_UNIT_PRICED_MODEL}",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_billable_unit": 0.03},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"fal_ai/{FAL_FLAT_PRICED_MODEL}",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image": FAL_FLAT_PRICE},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("fal_ai_stream_flag_models")
async def test_a_fal_submit_relayed_as_a_stream_records_its_creator_and_polls_it():
    creators: Final = _CreatorRows()
    fetch: Final = _FirstPoll()
    passthrough_logging: Final = PassThroughEndpointLogging(
        background_response_creators=PrismaBackgroundResponseCreatorStore(table=lambda: creators, timeout_seconds=5),
        fal_ai_job_poller_=BackgroundResponsePoller(
            fetch=fetch,
            schedule=PollSchedule(initial_interval_seconds=0.001, max_interval_seconds=0.001, timeout_seconds=5.0),
            database_configured=lambda: True,
        ),
    )
    submit_body: Final = {"prompt": "a red cube", "stream": True}
    submit: Final = httpx.Request(
        "POST", f"{FAL_QUEUE_URL}/{FAL_UNIT_PRICED_MODEL}", headers={"authorization": "Key upstream"}, json=submit_body
    )
    queued: Final = json.dumps({"status": "IN_QUEUE", "request_id": FAL_REQUEST_ID}).encode()

    relayed: Final = [
        chunk
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=httpx.Response(200, request=submit, stream=_UpstreamStream((queued[:9], queued[9:]))),
            request_body=submit_body,
            litellm_logging_obj=_background_create_logging_obj("fal_ai"),
            endpoint_type=EndpointType.GENERIC,
            start_time=datetime(2025, 1, 1),
            passthrough_success_handler_obj=passthrough_logging,
            url_route=str(submit.url),
            route_streaming_logging=_no_stream_end_logging,
        )
    ]
    await GLOBAL_LOGGING_WORKER.flush()

    polled: Final = await asyncio.wait_for(fetch.request, timeout=5)
    assert b"".join(relayed) == queued
    assert set(creators.rows) == {FAL_REQUEST_ID}
    assert polled.url == httpx.URL(f"{FAL_QUEUE_URL}/synthetic/stream-flag-3d/requests/{FAL_REQUEST_ID}")
    assert ("authorization", "Key upstream") in polled.headers


@pytest.mark.usefixtures("fal_ai_stream_flag_models")
def test_a_flat_priced_fal_submit_relayed_as_a_stream_is_billed_its_request_price():
    logging_obj: Final = _background_create_logging_obj("fal_ai")

    _, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route=f"{FAL_QUEUE_URL}/{FAL_FLAT_PRICED_MODEL}",
        request_body={"prompt": "a red cube", "stream": True, "num_images": 2},
        endpoint_type=EndpointType.GENERIC,
        start_time=datetime(2025, 1, 1),
        raw_bytes=[json.dumps({"status": "IN_QUEUE", "request_id": FAL_REQUEST_ID}).encode()],
        end_time=datetime(2025, 1, 1),
        model=None,
    )

    assert kwargs["response_cost"] == pytest.approx(2 * FAL_FLAT_PRICE)
    assert kwargs["model"] == FAL_FLAT_PRICED_MODEL
    assert kwargs["custom_llm_provider"] == "fal_ai"


PRICED_STREAM_ANTHROPIC_MODEL: Final = "claude-stream-price-under-test"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_type,cost_per_request,expected",
    [
        (EndpointType.GENERIC, 0.5, 0.5),
        (EndpointType.GENERIC, 0.0, 0),
        (EndpointType.ANTHROPIC, 0.0, 10 * 0.001 + 5 * 0.002),
        (EndpointType.ANTHROPIC, None, 10 * 0.001 + 5 * 0.002),
        (EndpointType.ANTHROPIC, 0.5, 0.5),
    ],
)
async def test_a_stream_is_billed_the_configured_cost_per_request_and_keeps_its_token_cost_without_one(
    monkeypatch: pytest.MonkeyPatch, endpoint_type: EndpointType, cost_per_request: float | None, expected: float
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        PRICED_STREAM_ANTHROPIC_MODEL,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )
    message: Final = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": PRICED_STREAM_ANTHROPIC_MODEL,
        "content": [],
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    events: Final = (
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="priced-stream",
        function_id="priced-stream",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = "anthropic"
    logging_obj.model_call_details["passthrough_logging_payload"] = {"cost_per_request": cost_per_request}

    await PassThroughStreamingHandler.route_streaming_logging_to_handler(
        litellm_logging_obj=logging_obj,
        passthrough_success_handler_obj=PassThroughEndpointLogging(),
        url_route="https://upstream.example/v1/messages",
        request_body={"model": PRICED_STREAM_ANTHROPIC_MODEL, "stream": True},
        endpoint_type=endpoint_type,
        start_time=datetime(2025, 1, 1),
        raw_bytes=[f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events],
        end_time=datetime(2025, 1, 1),
    )
    await GLOBAL_LOGGING_WORKER.flush()

    assert logging_obj.model_call_details["standard_logging_object"]["response_cost"] == pytest.approx(expected)
    assert (logging_obj.model_call_details["response_cost"] or 0) == pytest.approx(expected)


_CHAT_USAGE: Final = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def _anthropic_bodies(model: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    message: Final = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    return message, [
        {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]


def _openai_chat_bodies(model: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    shared: Final = {"id": "chatcmpl-1", "created": 1, "model": model}
    message: Final = {"role": "assistant", "content": "hi"}
    return (
        {
            **shared,
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": _CHAT_USAGE,
        },
        [
            {
                **shared,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}],
                "usage": _CHAT_USAGE,
            }
        ],
    )


def _cohere_bodies(model: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    tokens: Final = {"input_tokens": 10, "output_tokens": 5}
    usage: Final = {"billed_units": tokens, "tokens": tokens}
    message: Final = {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}
    return (
        {"id": "c", "model": model, "finish_reason": "COMPLETE", "message": message, "usage": usage},
        [{"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": usage}}],
    )


def _openai_responses_bodies(model: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    response: Final = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": model,
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    return response, [{"type": "response.completed", "response": response}]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
@pytest.mark.parametrize("model", ["price-parity-under-test", "model-without-a-price"])
@pytest.mark.parametrize(
    ("url", "endpoint_type", "provider", "bodies"),
    [
        ("https://my.example/v1/messages", EndpointType.ANTHROPIC, "anthropic", _anthropic_bodies),
        ("https://api.openai.com/v1/chat/completions", EndpointType.OPENAI, "openai", _openai_chat_bodies),
        ("https://api.openai.com/v1/responses", EndpointType.OPENAI, "openai", _openai_responses_bodies),
        ("https://api.cohere.com/v2/chat", EndpointType.GENERIC, "cohere", _cohere_bodies),
    ],
    ids=["anthropic", "openai-chat", "openai-responses", "cohere"],
)
async def test_a_configured_cost_per_request_is_billed_the_same_streamed_and_not(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    endpoint_type: EndpointType,
    provider: str,
    bodies: Callable[[str], tuple[dict[str, object], list[dict[str, object]]]],
    model: str,
    stream: bool,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "price-parity-under-test",
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": provider,
            "mode": "chat",
        },
    )
    litellm.get_model_info.cache_clear()
    body, events = bodies(model)
    request_body: Final[dict[str, object]] = {"model": model, "stream": stream}
    payload: Final = PassthroughStandardLoggingPayload(url=url, request_body=request_body, cost_per_request=0.5)
    now: Final = datetime(2025, 1, 1)
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "ping"}],
        stream=stream,
        call_type="pass_through_endpoint",
        start_time=now,
        litellm_call_id="price-parity",
        function_id="price-parity",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = provider
    logging_obj.model_call_details["passthrough_logging_payload"] = payload

    if stream:
        await PassThroughStreamingHandler.route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=PassThroughEndpointLogging(),
            url_route=url,
            request_body=request_body,
            endpoint_type=endpoint_type,
            start_time=now,
            raw_bytes=[f"data: {json.dumps(event)}\n\n".encode() for event in events],
            end_time=now,
        )
    else:
        await PassThroughEndpointLogging().pass_through_async_success_handler(
            httpx_response=httpx.Response(200, json=body, request=httpx.Request("POST", url)),
            response_body=body,
            logging_obj=logging_obj,
            url_route=url,
            result="",
            start_time=now,
            end_time=now,
            cache_hit=False,
            request_body=request_body,
            passthrough_logging_payload=payload,
            custom_llm_provider=provider,
        )
    await GLOBAL_LOGGING_WORKER.flush()

    assert logging_obj.model_call_details["standard_logging_object"]["response_cost"] == 0.5
    assert logging_obj.model_call_details["response_cost"] == 0.5
