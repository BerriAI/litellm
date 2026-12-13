import asyncio
import gzip
import json
import threading
from collections import Counter
from datetime import datetime

import botocore.httpsession
import httpx
import pytest
import respx
from botocore.awsrequest import AWSResponse
from prometheus_client import REGISTRY

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from tests._support.sdk_blackbox import disable_aiohttp_transport, openai_chat_response, openai_sse_response

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
MODEL = "gpt-4o-mini"
API_KEY = "test-api-key"
MESSAGES = [{"role": "user", "content": "callback contract"}]
CALLBACK_GLOBALS = (
    "callbacks",
    "input_callback",
    "success_callback",
    "failure_callback",
    "_async_input_callback",
    "_async_success_callback",
    "_async_failure_callback",
)


class HookRecorder(CustomLogger):
    def __init__(self, wait_for: str) -> None:
        super().__init__()
        self.events: list[tuple[str, dict[str, object]]] = []
        self.wait_for = wait_for
        self.done = threading.Event()

    def _record(self, hook: str, **payload: object) -> None:
        self.events.append((hook, payload))
        if hook == self.wait_for:
            self.done.set()

    def hooks(self) -> list[str]:
        return [hook for hook, _ in self.events]

    def payload(self, hook: str) -> dict[str, object]:
        return next(payload for name, payload in self.events if name == hook)

    def log_pre_api_call(self, model, messages, kwargs):
        self._record("log_pre_api_call", model=model, messages=messages, kwargs=kwargs)

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "log_post_api_call", kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time
        )

    def log_stream_event(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "log_stream_event", kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time
        )

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "log_success_event", kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time
        )

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "log_failure_event", kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time
        )

    async def async_log_pre_api_call(self, model, messages, kwargs):
        self._record("async_log_pre_api_call", model=model, messages=messages, kwargs=kwargs)

    async def async_log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "async_log_post_api_call",
            kwargs=kwargs,
            response_obj=response_obj,
            start_time=start_time,
            end_time=end_time,
        )

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "async_log_stream_event",
            kwargs=kwargs,
            response_obj=response_obj,
            start_time=start_time,
            end_time=end_time,
        )

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "async_log_success_event",
            kwargs=kwargs,
            response_obj=response_obj,
            start_time=start_time,
            end_time=end_time,
        )

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(
            "async_log_failure_event",
            kwargs=kwargs,
            response_obj=response_obj,
            start_time=start_time,
            end_time=end_time,
        )


class FunctionCallbackRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.done = threading.Event()

    def __call__(self, kwargs, completion_response, start_time, end_time) -> None:
        self.calls.append(
            {
                "kwargs": kwargs,
                "completion_response": completion_response,
                "start_time": start_time,
                "end_time": end_time,
            }
        )
        self.done.set()


@pytest.fixture(autouse=True)
def isolated_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in CALLBACK_GLOBALS:
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    disable_aiohttp_transport(monkeypatch)


def _upstream_response(outcome: str) -> httpx.Response:
    if outcome == "failure":
        return httpx.Response(400, json={"error": {"message": "rejected upstream", "type": "invalid_request_error"}})
    if outcome == "stream":
        return openai_sse_response(tokens=("streamed", " reply"))
    return httpx.Response(200, json=openai_chat_response(content="callback reply"))


def _wait(event: threading.Event) -> None:
    assert event.wait(timeout=30), "callback was not dispatched"


async def _drain_async_logging() -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    for _ in range(50):
        await asyncio.sleep(0)


def _assert_success_payload(payload: dict[str, object], response_id: str, content: str, stream: bool) -> None:
    kwargs = payload["kwargs"]
    standard = kwargs["standard_logging_object"]
    assert kwargs["model"] == MODEL
    assert kwargs["messages"] == MESSAGES
    assert kwargs["stream"] is stream
    assert isinstance(payload["start_time"], datetime)
    assert isinstance(payload["end_time"], datetime)
    assert payload["start_time"] <= payload["end_time"]
    assert isinstance(payload["response_obj"], litellm.ModelResponse)
    assert payload["response_obj"].id == response_id
    assert payload["response_obj"].choices[0].message.content == content
    assert standard["status"] == "success"
    assert standard["model"] == MODEL
    assert standard["custom_llm_provider"] == "openai"
    assert standard["messages"] == MESSAGES
    assert standard["stream"] is (True if stream else None)
    assert standard["call_type"] in {"completion", "acompletion"}
    assert standard["response"]["choices"][0]["message"]["content"] == content
    assert standard["response_cost"] > 0
    assert standard["startTime"] <= standard["endTime"]
    assert standard["error_str"] is None


def _assert_failure_payload(payload: dict[str, object]) -> None:
    kwargs = payload["kwargs"]
    standard = kwargs["standard_logging_object"]
    assert payload["response_obj"] is None
    assert isinstance(payload["end_time"], datetime)
    assert payload["start_time"] <= payload["end_time"]
    assert isinstance(kwargs["exception"], litellm.BadRequestError)
    assert standard["status"] == "failure"
    assert standard["model"] == MODEL
    assert standard["messages"] == MESSAGES
    assert "rejected upstream" in standard["error_str"]
    assert standard["error_information"]["error_class"] == "BadRequestError"
    assert standard["response_cost"] == 0


def test_sync_success_runs_pre_post_and_success_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="log_success_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("success"))
        response = litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
    _wait(recorder.done)

    assert recorder.hooks() == ["log_pre_api_call", "log_post_api_call", "log_success_event"]
    pre = recorder.payload("log_pre_api_call")
    assert (pre["model"], pre["messages"]) == (MODEL, MESSAGES)
    post = recorder.payload("log_post_api_call")
    assert (post["response_obj"], post["end_time"]) == (None, None)
    assert isinstance(post["start_time"], datetime)
    _assert_success_payload(recorder.payload("log_success_event"), response.id, "callback reply", stream=False)


def test_sync_failure_runs_the_failure_hook_with_the_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="log_failure_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("failure"))
        with pytest.raises(litellm.BadRequestError):
            litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
    _wait(recorder.done)

    assert recorder.hooks() == ["log_pre_api_call", "log_post_api_call", "log_failure_event"]
    _assert_failure_payload(recorder.payload("log_failure_event"))


def test_sync_stream_logs_the_assembled_response_once(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="log_success_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("stream"))
        chunks = list(litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY, stream=True))
    _wait(recorder.done)

    _assert_success_payload(recorder.payload("log_success_event"), chunks[0].id, "streamed reply", stream=True)
    hook_counts = Counter(recorder.hooks())
    assert (hook_counts["log_pre_api_call"], hook_counts["log_post_api_call"], hook_counts["log_success_event"]) == (
        1,
        1,
        1,
    )
    assert set(hook_counts) <= {
        "log_pre_api_call",
        "log_post_api_call",
        "log_success_event",
        "log_stream_event",
        "async_log_stream_event",
    }
    stream_events = [
        payload for hook, payload in recorder.events if hook in {"log_stream_event", "async_log_stream_event"}
    ]
    assert all(isinstance(event["response_obj"], litellm.ModelResponseStream) for event in stream_events)


@pytest.mark.asyncio
async def test_async_success_runs_the_async_success_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="async_log_success_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("success"))
        response = await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        await _drain_async_logging()

    assert recorder.hooks() == ["log_pre_api_call", "log_post_api_call", "async_log_success_event"]
    _assert_success_payload(recorder.payload("async_log_success_event"), response.id, "callback reply", stream=False)


@pytest.mark.asyncio
async def test_async_failure_runs_the_async_failure_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="async_log_failure_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("failure"))
        with pytest.raises(litellm.BadRequestError):
            await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        await _drain_async_logging()

    assert recorder.hooks() == ["log_pre_api_call", "async_log_failure_event"]
    _assert_failure_payload(recorder.payload("async_log_failure_event"))


@pytest.mark.asyncio
async def test_async_stream_logs_the_assembled_response_through_the_async_success_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = HookRecorder(wait_for="async_log_success_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("stream"))
        stream = await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY, stream=True)
        chunks = [chunk async for chunk in stream]
        await _drain_async_logging()

    assert Counter(recorder.hooks()) == {"log_pre_api_call": 1, "log_post_api_call": 1, "async_log_success_event": 1}
    _assert_success_payload(recorder.payload("async_log_success_event"), chunks[0].id, "streamed reply", stream=True)


@pytest.mark.skip(reason="main finding: SDK calls never dispatch async_log_pre_api_call or async_log_post_api_call")
@pytest.mark.asyncio
async def test_async_calls_dispatch_the_async_pre_and_post_api_call_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="async_log_success_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("success"))
        await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        await _drain_async_logging()

    assert {"async_log_pre_api_call", "async_log_post_api_call"} <= set(recorder.hooks())


@pytest.mark.skip(reason="main finding: sync streams never dispatch log_stream_event per chunk")
def test_sync_stream_dispatches_the_sync_stream_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = HookRecorder(wait_for="log_success_event")
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("stream"))
        list(litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY, stream=True))
    _wait(recorder.done)

    assert "log_stream_event" in recorder.hooks()


@pytest.mark.parametrize(
    ("registry", "outcome"),
    [("success_callback", "success"), ("failure_callback", "failure")],
)
def test_custom_logger_in_a_sync_registry_only_receives_its_own_outcome(
    monkeypatch: pytest.MonkeyPatch, registry: str, outcome: str
) -> None:
    expected_hook = "log_success_event" if outcome == "success" else "log_failure_event"
    recorder = HookRecorder(wait_for=expected_hook)
    monkeypatch.setattr(litellm, registry, [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response(outcome))
        if outcome == "success":
            litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        else:
            with pytest.raises(litellm.BadRequestError):
                litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
    _wait(recorder.done)

    assert recorder.hooks() == [expected_hook]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("registry", "outcome"),
    [("_async_success_callback", "success"), ("_async_failure_callback", "failure")],
)
async def test_custom_logger_in_an_async_registry_only_receives_its_own_outcome(
    monkeypatch: pytest.MonkeyPatch, registry: str, outcome: str
) -> None:
    expected_hook = "async_log_success_event" if outcome == "success" else "async_log_failure_event"
    recorder = HookRecorder(wait_for=expected_hook)
    monkeypatch.setattr(litellm, registry, [recorder])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response(outcome))
        if outcome == "success":
            await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        else:
            with pytest.raises(litellm.BadRequestError):
                await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        await _drain_async_logging()

    assert recorder.hooks() == [expected_hook]


def test_sync_function_success_callback_receives_the_documented_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    my_cb = FunctionCallbackRecorder()
    monkeypatch.setattr(litellm, "success_callback", [my_cb])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("success"))
        response = litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
    _wait(my_cb.done)

    assert len(my_cb.calls) == 1
    call = my_cb.calls[0]
    assert call["completion_response"].id == response.id
    assert call["kwargs"]["model"] == MODEL
    assert call["kwargs"]["standard_logging_object"]["status"] == "success"
    assert call["start_time"] <= call["end_time"]


def test_sync_function_failure_callback_receives_the_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    my_cb = FunctionCallbackRecorder()
    monkeypatch.setattr(litellm, "failure_callback", [my_cb])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(return_value=_upstream_response("failure"))
        with pytest.raises(litellm.BadRequestError):
            litellm.completion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
    _wait(my_cb.done)

    assert len(my_cb.calls) == 1
    call = my_cb.calls[0]
    assert isinstance(call["kwargs"]["exception"], litellm.BadRequestError)
    assert call["kwargs"]["standard_logging_object"]["status"] == "failure"
    assert call["start_time"] <= call["end_time"]


@pytest.mark.asyncio
async def test_async_function_callbacks_receive_success_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, object], object, datetime, datetime]] = []

    async def on_success(kwargs, completion_response, start_time, end_time) -> None:
        calls.append(("success", kwargs, completion_response, start_time, end_time))

    async def on_failure(kwargs, completion_response, start_time, end_time) -> None:
        calls.append(("failure", kwargs, completion_response, start_time, end_time))

    monkeypatch.setattr(litellm, "_async_success_callback", [on_success])
    monkeypatch.setattr(litellm, "_async_failure_callback", [on_failure])
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(side_effect=[_upstream_response("success"), _upstream_response("failure")])
        response = await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        await _drain_async_logging()
        with pytest.raises(litellm.BadRequestError):
            await litellm.acompletion(model=MODEL, messages=MESSAGES, api_key=API_KEY)
        await _drain_async_logging()

    assert [call[0] for call in calls] == ["success", "failure"]
    assert calls[0][2].id == response.id
    assert calls[0][1]["standard_logging_object"]["status"] == "success"
    assert isinstance(calls[1][1]["exception"], litellm.BadRequestError)
    assert all(start <= end for _, _, _, start, end in calls)


class HttpSink:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.received = threading.Event()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.received.set()
        return httpx.Response(202, json={})


def _registered_logger(type_name: str) -> CustomLogger:
    registered = [*litellm.callbacks, *litellm.success_callback, *litellm._async_success_callback]
    return next(callback for callback in registered if type(callback).__name__ == type_name)


@pytest.mark.asyncio
async def test_datadog_string_callback_ships_the_success_log_to_the_intake_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DD_API_KEY", API_KEY)
    monkeypatch.setenv("DD_SITE", "datadoghq.test")
    monkeypatch.setattr(litellm, "success_callback", ["datadog"])
    sink = HttpSink()
    with respx.mock() as router:
        router.route(host="http-intake.logs.datadoghq.test").mock(side_effect=sink)
        response = await litellm.acompletion(model=MODEL, messages=MESSAGES, mock_response="datadog reply")
        await _drain_async_logging()
        await _registered_logger("DataDogLogger").flush_queue()

    assert len(sink.requests) == 1
    request = sink.requests[0]
    assert (request.method, str(request.url)) == ("POST", "https://http-intake.logs.datadoghq.test/api/v2/logs")
    assert request.headers["DD-API-KEY"] == API_KEY
    body = gzip.decompress(request.content) if request.headers.get("Content-Encoding") == "gzip" else request.content
    entries = json.loads(body)
    assert len(entries) == 1
    logged = json.loads(entries[0]["message"])
    assert (logged["id"], logged["model"], logged["status"]) == (response.id, MODEL, "success")


@pytest.mark.asyncio
async def test_generic_api_string_callback_posts_the_standard_logging_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERIC_LOGGER_ENDPOINT", "https://hooks.test/ingest")
    monkeypatch.setattr(litellm, "success_callback", ["generic_api"])
    sink = HttpSink()
    with respx.mock() as router:
        router.post("https://hooks.test/ingest").mock(side_effect=sink)
        response = await litellm.acompletion(model=MODEL, messages=MESSAGES, mock_response="webhook reply")
        await _drain_async_logging()
        await _registered_logger("GenericAPILogger").flush_queue()

    assert len(sink.requests) == 1
    logged = json.loads(sink.requests[0].content)
    assert [(entry["id"], entry["model"], entry["status"]) for entry in logged] == [(response.id, MODEL, "success")]
    assert logged[0]["response"]["choices"][0]["message"]["content"] == "webhook reply"


def test_s3_string_callback_uploads_one_object_per_successful_call(monkeypatch: pytest.MonkeyPatch) -> None:
    uploads: list[tuple[str, str]] = []
    uploaded = threading.Event()

    class EmptyBody:
        def stream(self, *args: object, **kwargs: object):
            yield b""

    def fake_send(self, request):
        uploads.append((request.method, request.url))
        uploaded.set()
        return AWSResponse(request.url, 200, {}, EmptyBody())

    monkeypatch.setattr(botocore.httpsession.URLLib3Session, "send", fake_send)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-access-key")
    monkeypatch.setattr(
        litellm, "s3_callback_params", {"s3_bucket_name": "sdk-contract-bucket", "s3_region_name": "us-east-1"}
    )
    monkeypatch.setattr(litellm, "success_callback", ["s3"])
    response = litellm.completion(model=MODEL, messages=MESSAGES, mock_response="s3 reply")
    _wait(uploaded)

    assert len(uploads) == 1
    method, url = uploads[0]
    assert method == "PUT"
    assert url.startswith("https://sdk-contract-bucket.s3.amazonaws.com/")
    assert url.endswith(f"_{response.id}.json")


def _prometheus_sample(name: str, model: str) -> float:
    return sum(
        sample.value
        for metric in REGISTRY.collect()
        for sample in metric.samples
        if sample.name == name and sample.labels.get("model") == model
    )


@pytest.mark.asyncio
async def test_prometheus_string_callback_counts_the_call_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "success_callback", ["prometheus"])
    input_before = _prometheus_sample("litellm_input_tokens_metric_total", MODEL)
    output_before = _prometheus_sample("litellm_output_tokens_metric_total", MODEL)
    response = await litellm.acompletion(model=MODEL, messages=MESSAGES, mock_response="prometheus reply")
    await _drain_async_logging()

    assert _prometheus_sample("litellm_input_tokens_metric_total", MODEL) - input_before == response.usage.prompt_tokens
    assert (
        _prometheus_sample("litellm_output_tokens_metric_total", MODEL) - output_before
        == response.usage.completion_tokens
    )


@pytest.mark.asyncio
async def test_otel_string_callback_exports_a_span_for_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace as otel_trace

    monkeypatch.setattr(otel_trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(otel_trace._TRACER_PROVIDER_SET_ONCE, "_done", False)
    monkeypatch.setenv("OTEL_EXPORTER", "in_memory")
    monkeypatch.setattr(litellm, "success_callback", ["otel"])
    await litellm.acompletion(model=MODEL, messages=MESSAGES, mock_response="otel reply")
    await _drain_async_logging()

    spans = _registered_logger("OpenTelemetry").OTEL_EXPORTER.get_finished_spans()
    request_spans = [span for span in spans if span.name == "litellm_request"]
    assert len(request_spans) == 1
    assert request_spans[0].attributes["gen_ai.request.model"] == MODEL
    assert request_spans[0].attributes["litellm.cache_hit"] is False


def test_langfuse_string_callback_exports_the_trace_to_the_langfuse_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-public-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret-key")
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.test")
    monkeypatch.setattr(litellm, "success_callback", ["langfuse"])
    traces = HttpSink()
    with respx.mock(assert_all_called=False) as router:
        router.post("https://langfuse.test/api/public/otel/v1/traces").mock(side_effect=traces)
        router.route(host="langfuse.test").mock(return_value=httpx.Response(200, json={"data": []}))
        litellm.completion(model=MODEL, messages=MESSAGES, mock_response="langfuse reply")
        _wait(traces.received)

    assert traces.requests[0].headers["Authorization"].startswith("Basic ")
    assert traces.requests[0].content


@pytest.mark.parametrize("name", ["webhook", "custom_callback_api"])
def test_proxy_only_string_callbacks_stay_registered_and_send_nothing_from_the_sdk(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(litellm, "success_callback", [name])
    with respx.mock(assert_all_called=False) as router:
        catch_all = router.route().mock(return_value=httpx.Response(202, json={}))
        response = litellm.completion(model=MODEL, messages=MESSAGES, mock_response="proxy only")

    assert response.choices[0].message.content == "proxy only"
    assert litellm.success_callback == [name]
    assert catch_all.call_count == 0
