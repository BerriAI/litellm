"""Tests for the Langfuse OTel v2 loggers: the trace name and the root observation's input and output are
stamped from the request task while the root span is still recording, so Langfuse can show them on the trace."""

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime, timezone
from typing import Final

import pytest

pytest.importorskip("opentelemetry")

from opentelemetry import trace  # noqa: E402  # needs the importorskip above
from opentelemetry.context import Context  # noqa: E402  # needs the importorskip above
from opentelemetry.sdk.trace import SpanLimits, TracerProvider  # noqa: E402  # needs the importorskip above
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402  # needs the importorskip above
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import SpanKind  # noqa: E402

import litellm  # noqa: E402
from litellm.constants import REDACTED_BY_LITELLM  # noqa: E402
from litellm.caching.dual_cache import DualCache  # noqa: E402
from litellm.integrations.otel.logger import OpenTelemetryV2, build_otel_v2_logger  # noqa: E402
from litellm.integrations.otel.model.config import (  # noqa: E402
    ExporterOwner,
    ExporterSpec,
    OpenTelemetryV2Config,
    is_otel_v2_enabled,
)
from litellm.integrations.otel.model.destination import OtelDestination  # noqa: E402
from litellm.integrations.otel.model.request_io import request_input  # noqa: E402
from litellm.integrations.otel.model.spans import LITELLM_PROXY_REQUEST_SPAN_NAME, SpanRole  # noqa: E402
from litellm.integrations.otel.plumbing import context as otel_context  # noqa: E402
from litellm.integrations.otel.plumbing import providers  # noqa: E402
from litellm.integrations.otel.plumbing.context import set_request_root_span  # noqa: E402
from litellm.litellm_core_utils import litellm_logging  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import Logging, _maybe_construct_otel_v2  # noqa: E402
from litellm.proxy._types import UserAPIKeyAuth  # noqa: E402
from litellm.proxy.utils import ProxyLogging  # noqa: E402
from litellm.types.llms.openai import (  # noqa: E402
    ResponseCompletedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from litellm.types.utils import (  # noqa: E402
    Choices,
    Delta,
    Embedding,
    EmbeddingResponse,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)

INPUT_ATTR: Final = "langfuse.observation.input"
OUTPUT_ATTR: Final = "langfuse.observation.output"
TRACE_NAME_ATTR: Final = "langfuse.trace.name"
COMPLETION_START_ATTR: Final = "langfuse.observation.completion_start_time"
TRACE_CONTROL_ATTRS: Final = (TRACE_NAME_ATTR, "user.id", "session.id", "langfuse.trace.tags")
CHAT_DATA: Final = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "ping"}]}


@pytest.fixture(autouse=True)
def _reset_request_root_span():
    otel_context._request_root_span.set(None)
    yield
    otel_context._request_root_span.set(None)


def _logger(
    *,
    capture: str = "span_only",
    mappers: Sequence[str] = ("genai", "langfuse"),
    settings: Mapping[str, object] | None = None,
):
    cfg = OpenTelemetryV2Config(exporter="in_memory", mapper_names=list(mappers), capture_message_content=capture)
    exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=exporter)
    return build_otel_v2_logger(config=cfg, tracer_provider=tracer_provider, settings=settings or {}), exporter


def _start_root(logger: OpenTelemetryV2, parent_context: Context | None = None):
    root: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME, parent_context)
    set_request_root_span(root)
    return root


def _root_attrs(exporter):
    by_name = {span.name: span for span in exporter.get_finished_spans()}
    return dict(by_name[LITELLM_PROXY_REQUEST_SPAN_NAME].attributes or {})


def _run_request(logger, data: dict, call_type: str, response: object):
    root = _start_root(logger)
    asyncio.run(logger.async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, call_type))
    asyncio.run(logger.async_post_call_success_hook(data=data, user_api_key_dict=UserAPIKeyAuth(), response=response))
    root.end()


async def _relay(logger, chunks: Sequence[object], data: dict) -> list[object]:
    async def source() -> AsyncIterator[object]:
        for chunk in chunks:
            yield chunk

    return [chunk async for chunk in logger.async_post_call_streaming_iterator_hook(UserAPIKeyAuth(), source(), data)]


def _run_stream(logger, data: dict, chunks: Sequence[object]) -> list[object]:
    root = _start_root(logger)
    asyncio.run(logger.async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion"))
    relayed = asyncio.run(_relay(logger, chunks, data))
    root.end()
    return relayed


def _chat_chunk(content: str | None, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-1",
        created=1,
        model="gpt-5.4-mini",
        choices=[StreamingChoices(index=0, delta=Delta(content=content), finish_reason=finish_reason)],
    )


def _responses_api_response() -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_1",
        created_at=1,
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "pong", "annotations": []}],
            }
        ],
    )


def _anthropic_sse_frames() -> tuple[bytes, ...]:
    events = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "po"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ng"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )
    return tuple(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)


def test_chat_request_stamps_root_observation_input_and_output():
    logger, exporter = _logger()
    response = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])

    _run_request(logger, CHAT_DATA, "acompletion", response)

    attrs = _root_attrs(exporter)
    assert json.loads(attrs[INPUT_ATTR]) == [{"role": "user", "content": "ping"}]
    output = json.loads(attrs[OUTPUT_ATTR])
    assert [(turn["role"], turn["content"]) for turn in output] == [("assistant", "pong")]


def test_root_observation_keeps_non_ascii_text_readable():
    logger, exporter = _logger()
    data: Final = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "Какая погода в Токио?"}]}
    response: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content="half \ud83d 東京"))])

    _run_request(logger, data, "acompletion", response)

    attrs: Final = _root_attrs(exporter)
    assert attrs[INPUT_ATTR] == '[{"role": "user", "content": "Какая погода в Токио?"}]'
    assert '"content": "half \\ud83d 東京"' in attrs[OUTPUT_ATTR]
    assert attrs[OUTPUT_ATTR].encode("utf-8")


@pytest.mark.parametrize(
    ("excluded", "kept", "dropped"),
    [(["messages"], OUTPUT_ATTR, INPUT_ATTR), (["response"], INPUT_ATTR, OUTPUT_ATTR)],
    ids=["messages", "response"],
)
def test_root_observation_leaves_out_logging_fields_the_admin_excluded(
    monkeypatch: pytest.MonkeyPatch, excluded: list[str], kept: str, dropped: str
) -> None:
    monkeypatch.setattr(litellm, "standard_logging_payload_excluded_fields", excluded)
    logger, exporter = _logger()
    response: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])

    _run_request(logger, CHAT_DATA, "acompletion", response)

    attrs: Final = _root_attrs(exporter)
    assert dropped not in attrs
    assert kept in attrs


def test_content_on_destination_stamps_langfuse_root_io_when_global_capture_is_off() -> None:
    logger, exporter = _logger(capture="no_content")
    destination: Final = OtelDestination(
        endpoint="https://team.example.com/api/public/otel",
        callback_name="langfuse_otel",
        capture_message_content="span_only",
    )
    token: Final = otel_context.set_request_destinations((destination,))
    try:
        response: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])
        _run_request(logger, CHAT_DATA, "acompletion", response)
    finally:
        otel_context.reset_request_destinations(token)

    attrs: Final = _root_attrs(exporter)
    assert json.loads(attrs[INPUT_ATTR]) == [{"role": "user", "content": "ping"}]
    assert json.loads(attrs[OUTPUT_ATTR]) == [{"role": "assistant", "content": "pong"}]


def test_responses_request_folds_instructions_into_input_and_stamps_output_items():
    logger, exporter = _logger()
    data = {"model": "gpt-5.4-mini", "instructions": "be terse", "input": "ping"}

    _run_request(logger, data, "aresponses", _responses_api_response())

    attrs = _root_attrs(exporter)
    assert json.loads(attrs[INPUT_ATTR]) == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "ping"},
    ]
    output = json.loads(attrs[OUTPUT_ATTR])
    assert output[0]["role"] == "assistant"
    assert output[0]["content"][0]["text"] == "pong"


def test_anthropic_messages_request_folds_system_into_input_and_stamps_content_blocks():
    logger, exporter = _logger()
    data = {"model": "claude-sonnet-4-5", "system": "be terse", "messages": [{"role": "user", "content": "ping"}]}
    response = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "pong"}]}

    _run_request(logger, data, "aanthropic_messages", response)

    attrs = _root_attrs(exporter)
    assert json.loads(attrs[INPUT_ATTR]) == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "ping"},
    ]
    assert json.loads(attrs[OUTPUT_ATTR]) == [{"role": "assistant", "content": [{"type": "text", "text": "pong"}]}]


def test_chat_stream_relays_chunks_untouched_and_stamps_assembled_output():
    logger, exporter = _logger()
    chunks = (_chat_chunk("po"), _chat_chunk("ng"), _chat_chunk(None, finish_reason="stop"))

    relayed = _run_stream(logger, CHAT_DATA, chunks)

    assert [id(chunk) for chunk in relayed] == [id(chunk) for chunk in chunks]
    output = json.loads(_root_attrs(exporter)[OUTPUT_ATTR])
    assert [(turn["role"], turn["content"]) for turn in output] == [("assistant", "pong")]


@pytest.mark.parametrize(
    ("terminal_event_class", "terminal_event_type"),
    [
        (ResponseCompletedEvent, ResponsesAPIStreamEvents.RESPONSE_COMPLETED),
        (ResponseIncompleteEvent, ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE),
    ],
)
def test_responses_stream_stamps_output_from_the_terminal_event(terminal_event_class, terminal_event_type):
    logger, exporter = _logger()
    terminal_event = terminal_event_class(type=terminal_event_type, response=_responses_api_response())
    chunks = ({"type": "response.created"}, {"type": "response.output_text.delta", "delta": "pong"}, terminal_event)

    relayed = _run_stream(logger, {"model": "gpt-5.4-mini", "input": "ping"}, chunks)

    assert relayed == list(chunks)
    output = json.loads(_root_attrs(exporter)[OUTPUT_ATTR])
    assert output[0]["content"][0]["text"] == "pong"


def test_anthropic_sse_stream_stamps_output_from_the_assembled_frames():
    logger, exporter = _logger()
    frames = _anthropic_sse_frames()

    relayed = _run_stream(
        logger, {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "ping"}]}, frames
    )

    assert relayed == list(frames)
    output = json.loads(_root_attrs(exporter)[OUTPUT_ATTR])
    assert [(turn["role"], turn["content"]) for turn in output] == [("assistant", "pong")]


def test_root_observation_io_survives_the_root_ending_before_the_success_callback():
    logger, exporter = _logger()
    response = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])
    root = _start_root(logger)
    asyncio.run(logger.async_pre_call_hook(UserAPIKeyAuth(), DualCache(), CHAT_DATA, "acompletion"))
    logger.log_pre_api_call(
        model="gpt-5.4-mini",
        messages=[],
        kwargs={"litellm_call_id": "call_1", "litellm_params": {"metadata": {}}},
    )
    asyncio.run(
        logger.async_post_call_success_hook(data=CHAT_DATA, user_api_key_dict=UserAPIKeyAuth(), response=response)
    )
    root.end()

    payload = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-5.4-mini",
        "messages": CHAT_DATA["messages"],
        "response": response.model_dump(),
        "status": "success",
        "litellm_call_id": "call_1",
        "metadata": {},
        "hidden_params": {},
    }
    asyncio.run(
        logger.async_log_success_event(
            {"standard_logging_object": payload, "litellm_params": {"metadata": {}}}, response, None, None
        )
    )

    attrs = _root_attrs(exporter)
    assert INPUT_ATTR in attrs and OUTPUT_ATTR in attrs
    generation = next(span for span in exporter.get_finished_spans() if span.name != LITELLM_PROXY_REQUEST_SPAN_NAME)
    assert OUTPUT_ATTR in dict(generation.attributes or {})


def test_root_input_is_the_request_as_the_pre_call_chain_left_it():
    logger, exporter = _logger()
    raw = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "my ssn is 123-45-6789"}]}
    masked = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "my ssn is [REDACTED]"}]}
    response = ModelResponse(choices=[Choices(message=Message(role="assistant", content="noted"))])
    root = _start_root(logger)
    asyncio.run(logger.async_pre_call_hook(UserAPIKeyAuth(), DualCache(), raw, "acompletion"))
    asyncio.run(logger.async_post_call_success_hook(data=masked, user_api_key_dict=UserAPIKeyAuth(), response=response))
    root.end()

    assert json.loads(_root_attrs(exporter)[INPUT_ATTR]) == masked["messages"]


def test_root_already_ended_is_left_alone():
    logger, exporter = _logger()
    response = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])
    root = _start_root(logger)
    root.end()

    asyncio.run(
        logger.async_post_call_success_hook(data=CHAT_DATA, user_api_key_dict=UserAPIKeyAuth(), response=response)
    )

    attrs = _root_attrs(exporter)
    assert INPUT_ATTR not in attrs and OUTPUT_ATTR not in attrs


def test_responses_without_a_message_body_stamp_neither_input_nor_output():
    logger, exporter = _logger()
    embedding = EmbeddingResponse(model="e", data=[Embedding(embedding=[0.1], index=0, object="embedding")])

    _run_request(logger, {"model": "e", "input": "ping"}, "aembedding", embedding)

    attrs = _root_attrs(exporter)
    assert INPUT_ATTR not in attrs and OUTPUT_ATTR not in attrs


def test_unrenderable_output_never_raises_into_the_request():
    logger, exporter = _logger()

    _run_request(logger, CHAT_DATA, "acompletion", object())

    attrs = _root_attrs(exporter)
    assert INPUT_ATTR not in attrs and OUTPUT_ATTR not in attrs


def _chat_data(litellm_params: Mapping[str, object]) -> dict[str, object]:
    logging_obj: Final = Logging(
        model="gpt-5.4-mini",
        messages=CHAT_DATA["messages"],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="chat-data",
        function_id="fn",
    )
    logging_obj.update_environment_variables(
        litellm_params=dict(litellm_params), optional_params={}, model="gpt-5.4-mini"
    )
    return {**CHAT_DATA, "litellm_logging_obj": logging_obj}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("global_redaction", "callback_settings"),
    [
        (True, {}),
        (False, {"message_logging": False}),
        (False, {"turn_off_message_logging": True}),
    ],
)
def test_turn_off_message_logging_keeps_the_prompt_and_reply_off_the_root_observation(
    monkeypatch: pytest.MonkeyPatch, stream: bool, global_redaction: bool, callback_settings: Mapping[str, bool]
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", global_redaction)
    logger, exporter = _logger(settings=callback_settings)
    chunks: Final = (_chat_chunk("po"), _chat_chunk("ng"), _chat_chunk(None, finish_reason="stop"))

    if stream:
        relayed: Final = _run_stream(logger, CHAT_DATA, chunks)
        assert [id(chunk) for chunk in relayed] == [id(chunk) for chunk in chunks]
    else:
        _run_request(
            logger,
            CHAT_DATA,
            "acompletion",
            ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))]),
        )

    attrs: Final = _root_attrs(exporter)
    assert INPUT_ATTR not in attrs and OUTPUT_ATTR not in attrs


@pytest.mark.parametrize(
    ("global_redaction", "headers", "stamped"),
    [
        (False, {"x-litellm-enable-message-redaction": "true"}, False),
        (True, {"litellm-disable-message-redaction": "true"}, True),
    ],
)
def test_the_request_redaction_headers_decide_the_root_observation_content(
    monkeypatch: pytest.MonkeyPatch, global_redaction: bool, headers: Mapping[str, str], stamped: bool
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", global_redaction)
    logger, exporter = _logger()

    _run_request(
        logger,
        _chat_data({"metadata": {"headers": dict(headers)}}),
        "acompletion",
        ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))]),
    )

    attrs: Final = _root_attrs(exporter)
    assert (INPUT_ATTR in attrs, OUTPUT_ATTR in attrs) == (stamped, stamped)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("litellm_params", "masked"),
    [
        pytest.param({"metadata": {"mask_input": True}}, (True, False), id="body-input"),
        pytest.param({"metadata": {"mask_output": True}}, (False, True), id="body-output"),
        pytest.param(
            {"proxy_server_request": {"headers": {"langfuse_mask_input": "true", "langfuse_mask_output": "true"}}},
            (True, True),
            id="headers",
        ),
        pytest.param(
            {
                "metadata": {"mask_input": True, "mask_output": True},
                "proxy_server_request": {"headers": {"langfuse_mask_input": "false", "langfuse_mask_output": "False"}},
            },
            (True, True),
            id="false-headers-cannot-unmask-body",
        ),
    ],
)
def test_mask_flags_redact_the_root_observation_input_and_output(
    litellm_params: Mapping[str, object], masked: tuple[bool, bool], stream: bool
) -> None:
    logger, exporter = _logger()
    data: Final = _chat_data(litellm_params)

    if stream:
        _run_stream(logger, data, (_chat_chunk("po"), _chat_chunk("ng"), _chat_chunk(None, finish_reason="stop")))
    else:
        _run_request(
            logger,
            data,
            "acompletion",
            ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))]),
        )

    attrs: Final = _root_attrs(exporter)
    assert (attrs[INPUT_ATTR] == REDACTED_BY_LITELLM, attrs[OUTPUT_ATTR] == REDACTED_BY_LITELLM) == masked
    assert ("ping" in attrs[INPUT_ATTR], "pong" in attrs[OUTPUT_ATTR]) == (not masked[0], not masked[1])


@pytest.mark.parametrize(
    ("settings", "stamped"),
    [
        pytest.param({}, True, id="that_logger_logs_message_content"),
        pytest.param({"message_logging": False}, False, id="that_logger_has_message_logging_off"),
        pytest.param({"turn_off_message_logging": True}, False, id="that_logger_turned_message_logging_off"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_a_root_another_logger_started_gets_root_observation_io_only_when_that_logger_logs_message_content(
    monkeypatch: pytest.MonkeyPatch, stream: bool, settings: Mapping[str, object], stamped: bool
) -> None:
    logger, langfuse_exporter = _logger()
    other_vendor, other_exporter = _logger(mappers=("genai",), settings=settings)
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [other_vendor, logger])
    root: Final = _start_root(other_vendor)

    if stream:
        asyncio.run(_relay(logger, (_chat_chunk("pong"), _chat_chunk(None, finish_reason="stop")), dict(CHAT_DATA)))
    else:
        asyncio.run(
            logger.async_post_call_success_hook(
                data=dict(CHAT_DATA),
                user_api_key_dict=UserAPIKeyAuth(),
                response=ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))]),
            )
        )
    root.end()

    attrs: Final = _root_attrs(other_exporter)
    assert (INPUT_ATTR in attrs, OUTPUT_ATTR in attrs) == (stamped, stamped)
    assert not langfuse_exporter.get_finished_spans()


def _inbound_traceparent() -> Context:
    caller: Final = trace.SpanContext(
        trace_id=0x4BF92F3577B34DA6A3CE929D0E0E4736,
        span_id=0x00F067AA0BA902B7,
        is_remote=True,
        trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(trace.NonRecordingSpan(caller))


def _run_named_request(
    logger: OpenTelemetryV2,
    exporter: InMemorySpanExporter,
    litellm_params: Mapping[str, object],
    parent_context: Context | None = None,
    *,
    cache_hit: bool = False,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    response: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])
    root: Final = _start_root(logger, parent_context)
    logger.log_pre_api_call(
        model="gpt-5.4-mini",
        messages=[],
        kwargs={"litellm_call_id": "call_1", "litellm_params": litellm_params, "call_type": "acompletion"},
    )
    root.end()
    payload: Final = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-5.4-mini",
        "messages": CHAT_DATA["messages"],
        "response": response.model_dump(),
        "status": "success",
        "litellm_call_id": "call_1",
        "metadata": {},
        "hidden_params": {},
    }
    asyncio.run(
        logger.async_log_success_event(
            {"standard_logging_object": payload, "litellm_params": litellm_params, "cache_hit": cache_hit},
            response,
            None,
            None,
        )
    )
    generation: Final = next(
        span for span in exporter.get_finished_spans() if span.name != LITELLM_PROXY_REQUEST_SPAN_NAME
    )
    return _root_attrs(exporter), dict(generation.attributes or {})


def _langfuse_and_collector_logger() -> tuple[OpenTelemetryV2, InMemorySpanExporter, InMemorySpanExporter]:
    exporters: Final = {}
    providers.register_exporter_factory(
        "langfuse_masked_view", lambda spec: exporters.setdefault(spec.owner, InMemorySpanExporter())
    )
    cfg: Final = OpenTelemetryV2Config(
        exporters=[
            ExporterSpec(
                kind="langfuse_masked_view",
                endpoint="http://langfuse.local",
                owner=ExporterOwner.LANGFUSE_OTEL,
                use_simple_processor=True,
            ),
            ExporterSpec(kind="langfuse_masked_view", endpoint="http://collector.local", use_simple_processor=True),
        ],
        mapper_names=["genai", "langfuse"],
        capture_message_content="span_only",
    )
    return build_otel_v2_logger(config=cfg), exporters[ExporterOwner.LANGFUSE_OTEL], exporters[None]


def _sent_text(attributes: Mapping[str, object]) -> str:
    return " ".join(str(value) for value in attributes.values())


@pytest.mark.parametrize(
    ("mask", "hidden", "shown"),
    [("mask_input", "ping", "pong"), ("mask_output", "pong", "ping")],
    ids=["input", "output"],
)
def test_langfuse_gets_no_raw_copy_of_a_masked_generation_input_or_output(mask: str, hidden: str, shown: str) -> None:
    logger, langfuse, collector = _langfuse_and_collector_logger()

    _, to_langfuse = _run_named_request(logger, langfuse, {"metadata": {mask: True}})
    to_collector: Final = next(
        span.attributes or {} for span in collector.get_finished_spans() if span.name != LITELLM_PROXY_REQUEST_SPAN_NAME
    )

    assert hidden not in _sent_text(to_langfuse)
    assert shown in _sent_text(to_langfuse)
    assert hidden in _sent_text(to_collector)


@pytest.mark.parametrize("capture", ["span_only", "no_content"])
def test_langfuse_trace_name_header_names_the_root_and_the_generation_over_body_metadata(capture):
    logger, exporter = _logger(capture=capture)

    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {
            "metadata": {"trace_name": "from-body"},
            "proxy_server_request": {"headers": {"langfuse_trace_name": "from-header"}},
        },
    )

    assert root_attrs[TRACE_NAME_ATTR] == "from-header"
    assert generation_attrs[TRACE_NAME_ATTR] == "from-header"


def test_body_metadata_trace_name_names_the_root_and_the_generation():
    logger, exporter = _logger()

    root_attrs, generation_attrs = _run_named_request(
        logger, exporter, {"metadata": {"trace_name": "from-body"}, "proxy_server_request": {"headers": {}}}
    )

    assert root_attrs[TRACE_NAME_ATTR] == "from-body"
    assert generation_attrs[TRACE_NAME_ATTR] == "from-body"


def test_unnamed_request_derives_the_trace_name_on_the_root_only():
    logger, exporter = _logger()

    root_attrs, generation_attrs = _run_named_request(logger, exporter, {"proxy_server_request": {"headers": {}}})

    assert root_attrs[TRACE_NAME_ATTR] == "litellm-acompletion"
    assert TRACE_NAME_ATTR not in generation_attrs


def test_unnamed_request_under_an_inbound_traceparent_leaves_the_trace_name_to_the_caller():
    logger, exporter = _logger()

    root_attrs, generation_attrs = _run_named_request(
        logger, exporter, {"proxy_server_request": {"headers": {}}}, _inbound_traceparent()
    )

    assert TRACE_NAME_ATTR not in root_attrs and TRACE_NAME_ATTR not in generation_attrs


def test_named_request_under_an_inbound_traceparent_keeps_the_caller_trace_name():
    logger, exporter = _logger()

    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {"metadata": {"trace_name": "from-body"}, "proxy_server_request": {"headers": {}}},
        _inbound_traceparent(),
    )

    assert root_attrs[TRACE_NAME_ATTR] == "from-body"
    assert generation_attrs[TRACE_NAME_ATTR] == "from-body"


UNNAMED: Final = {"proxy_server_request": {"headers": {}}}
JUDGE_PARAMS: Final = {"metadata": {"internal_call_origin": "llm_as_a_judge_guardrail"}}
CALLER_NAMES: Final = (
    {"metadata": {"trace_name": "from-caller"}, "proxy_server_request": {"headers": {}}},
    {"proxy_server_request": {"headers": {"langfuse_trace_name": "from-caller"}}},
)


def _root_trace_name_after(
    logger: OpenTelemetryV2,
    calls: Sequence[tuple[str, Mapping[str, object]]],
    root_logger: OpenTelemetryV2 | None = None,
) -> object:
    root: Final = _start_root(root_logger or logger)
    for index, (call_type, litellm_params) in enumerate(calls):
        logger.log_pre_api_call(
            model="gpt-5.4-mini",
            messages=[],
            kwargs={"litellm_call_id": f"call_{index}", "litellm_params": litellm_params, "call_type": call_type},
        )
    root.end()
    return dict(root.attributes or {}).get(TRACE_NAME_ATTR)


@pytest.mark.parametrize("later", [JUDGE_PARAMS, UNNAMED], ids=["litellm-sub-call", "untagged-call"])
@pytest.mark.parametrize("caller", CALLER_NAMES, ids=["body", "header"])
def test_a_later_call_in_the_request_keeps_the_caller_trace_name_on_the_root(
    caller: Mapping[str, object], later: Mapping[str, object]
) -> None:
    logger, _ = _logger()

    assert _root_trace_name_after(logger, (("acompletion", caller), ("acompletion", later))) == "from-caller"


@pytest.mark.parametrize("caller", CALLER_NAMES, ids=["body", "header"])
def test_a_caller_trace_name_replaces_the_name_an_earlier_call_derived(caller: Mapping[str, object]) -> None:
    logger, _ = _logger()

    assert _root_trace_name_after(logger, (("acompletion", JUDGE_PARAMS), ("acompletion", caller))) == "from-caller"


def test_a_later_call_keeps_the_trace_name_the_first_call_derived():
    logger, _ = _logger()

    assert (
        _root_trace_name_after(logger, (("anthropic_messages", UNNAMED), ("acompletion", UNNAMED)))
        == "litellm-anthropic_messages"
    )


def test_a_litellm_sub_call_before_the_request_call_leaves_the_trace_name_to_the_request_call():
    logger, _ = _logger()

    assert (
        _root_trace_name_after(logger, (("acompletion", JUDGE_PARAMS), ("anthropic_messages", UNNAMED)))
        == "litellm-anthropic_messages"
    )


def test_a_root_another_vendor_started_gets_no_derived_trace_name():
    logger, _ = _logger()
    other_vendor, _ = _logger(mappers=("genai",))

    assert _root_trace_name_after(logger, (("acompletion", UNNAMED),), root_logger=other_vendor) is None


@pytest.mark.parametrize("caller", CALLER_NAMES, ids=["body", "header"])
def test_a_root_another_vendor_started_still_gets_the_caller_trace_name(caller: Mapping[str, object]) -> None:
    logger, _ = _logger()
    other_vendor, _ = _logger(mappers=("genai",))

    assert _root_trace_name_after(logger, (("acompletion", caller),), root_logger=other_vendor) == "from-caller"


@pytest.mark.parametrize("capture", ["span_only", "no_content"])
def test_body_metadata_user_session_and_tags_land_on_the_root_and_the_generation(capture):
    logger, exporter = _logger(capture=capture)

    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {
            "metadata": {
                "trace_user_id": "user-42",
                "session_id": "session-7",
                "tags": ["prod", "eval", "nightly"],
                "user_api_key_team_id": "team-from-proxy",
            },
            "proxy_server_request": {"headers": {}},
        },
    )

    for attrs in (root_attrs, generation_attrs):
        assert attrs["user.id"] == "user-42"
        assert attrs["session.id"] == "session-7"
        assert tuple(attrs["langfuse.trace.tags"]) == ("prod", "eval", "nightly")
    assert root_attrs[TRACE_NAME_ATTR] == "litellm-acompletion"
    assert TRACE_NAME_ATTR not in generation_attrs


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(
    ("caller_tags", "cache_hit"), [([], False), (["caller-tag", "user_api_key_alias:team-a"], True)]
)
def test_langfuse_default_tags_are_added_to_the_request_and_generation(
    monkeypatch: pytest.MonkeyPatch, metadata_key: str, caller_tags: list[str], cache_hit: bool
) -> None:
    monkeypatch.setattr(litellm, "langfuse_default_tags", ["user_api_key_alias", "cache_hit", "missing"])
    logger, exporter = _logger(capture="no_content")

    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {metadata_key: {"user_api_key_alias": "team-a", "tags": caller_tags}},
        cache_hit=cache_hit,
    )

    request_tags: Final = tuple(dict.fromkeys([*caller_tags, "user_api_key_alias:team-a"]))
    assert tuple(root_attrs["langfuse.trace.tags"]) == request_tags
    assert tuple(generation_attrs["langfuse.trace.tags"]) == (*request_tags, f"cache_hit:{cache_hit}")


def test_langfuse_default_tags_respect_redact_user_api_key_info(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm, "langfuse_default_tags", ["user_api_key_alias", "team_id", "team_alias", "environment"]
    )
    monkeypatch.setattr(litellm, "redact_user_api_key_info", True)
    logger, exporter = _logger(capture="no_content")
    metadata: Final = {
        "user_api_key_alias": "key-a",
        "team_id": "team-1",
        "team_alias": "team-a",
        "environment": "prod",
    }

    root_attrs, generation_attrs = _run_named_request(logger, exporter, {"metadata": metadata})

    for attrs in (root_attrs, generation_attrs):
        assert tuple(attrs["langfuse.trace.tags"]) == ("environment:prod",)


def test_a_key_scoped_langfuse_destination_gets_default_tags_from_a_logger_without_the_langfuse_mapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "langfuse_default_tags", ["environment"])
    logger, exporter = _logger(mappers=("genai",))
    destination: Final = OtelDestination(
        endpoint="https://team.example.com/api/public/otel", callback_name="langfuse_otel"
    )
    token: Final = otel_context.set_request_destinations((destination,))
    try:
        _, generation_attrs = _run_named_request(logger, exporter, {"metadata": {"environment": "prod"}})
    finally:
        otel_context.reset_request_destinations(token)

    assert tuple(generation_attrs["langfuse.trace.tags"]) == ("environment:prod",)


def test_a_litellm_sub_call_keeps_the_caller_tags_on_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "langfuse_default_tags", ["proxy_base_url"])
    monkeypatch.setenv("PROXY_BASE_URL", "http://proxy.test")
    logger, _ = _logger()
    root: Final = _start_root(logger)

    for index, litellm_params in enumerate(({"metadata": {"tags": ["caller-tag"]}}, JUDGE_PARAMS)):
        logger.log_pre_api_call(
            model="gpt-5.4-mini",
            messages=[],
            kwargs={"litellm_call_id": f"call_{index}", "litellm_params": litellm_params, "call_type": "acompletion"},
        )
    root.end()

    assert tuple(dict(root.attributes or {})["langfuse.trace.tags"]) == (
        "caller-tag",
        "proxy_base_url:http://proxy.test",
    )


@pytest.mark.parametrize("sub_call_params", [{}, {"litellm_metadata": {"team": "red"}}], ids=["bare", "identity"])
@pytest.mark.parametrize("sub_call_first", [False, True])
@pytest.mark.parametrize("caller_tags", [["caller-tag"], []], ids=["tagged", "untagged"])
def test_an_unmarked_sub_call_keeps_the_request_tags_on_the_root(
    monkeypatch: pytest.MonkeyPatch,
    sub_call_params: Mapping[str, object],
    sub_call_first: bool,
    caller_tags: list[str],
) -> None:
    monkeypatch.setattr(litellm, "langfuse_default_tags", ["proxy_base_url", "team", "app"])
    monkeypatch.setenv("PROXY_BASE_URL", "http://proxy.test")
    logger, _ = _logger()
    root: Final = _start_root(logger)
    request_params: Final = {"metadata": {"tags": caller_tags, "team": "red", "app": "web"}}

    calls: Final = (sub_call_params, request_params) if sub_call_first else (request_params, sub_call_params)
    for index, litellm_params in enumerate(calls):
        logger.log_pre_api_call(
            model="gpt-5.4-mini",
            messages=[],
            kwargs={"litellm_call_id": f"call_{index}", "litellm_params": litellm_params, "call_type": "acompletion"},
        )
    root.end()

    tags: Final = tuple(dict(root.attributes or {})["langfuse.trace.tags"])
    assert sorted(tags) == sorted((*caller_tags, "proxy_base_url:http://proxy.test", "team:red", "app:web"))


def test_caller_metadata_cannot_override_proxy_values_in_langfuse_default_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "langfuse_default_tags", ["model_group", "environment"])
    logger, exporter = _logger(capture="no_content")

    # Routes such as /v1/messages keep the caller's metadata in "metadata" and the proxy's in "litellm_metadata"
    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {
            "metadata": {"model_group": "spoofed", "environment": "prod"},
            "litellm_metadata": {"model_group": "real-group"},
        },
    )

    for attrs in (root_attrs, generation_attrs):
        assert tuple(attrs["langfuse.trace.tags"]) == ("model_group:real-group", "environment:prod")


def test_langfuse_user_and_session_headers_beat_body_metadata_on_both_spans():
    logger, exporter = _logger()

    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {
            "metadata": {"trace_user_id": "from-body", "session_id": "from-body"},
            "proxy_server_request": {
                "headers": {"langfuse_trace_user_id": "from-header", "langfuse_session_id": "from-header-s"}
            },
        },
    )

    for attrs in (root_attrs, generation_attrs):
        assert attrs["user.id"] == "from-header"
        assert attrs["session.id"] == "from-header-s"


def test_caller_metadata_cannot_override_the_proxy_team_identity():
    logger, exporter = _logger()
    response: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])
    litellm_params: Final = {
        "metadata": {"trace_user_id": "u", "trace_metadata": {"team_id": "spoofed"}, "team_id": "spoofed"}
    }
    logger.log_pre_api_call(
        model="gpt-5.4-mini", messages=[], kwargs={"litellm_call_id": "call_1", "litellm_params": litellm_params}
    )
    payload: Final = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-5.4-mini",
        "messages": CHAT_DATA["messages"],
        "response": response.model_dump(),
        "status": "success",
        "litellm_call_id": "call_1",
        "metadata": {
            "user_api_key_team_id": "real-team",
            "user_api_key_team_alias": "real-alias",
            "team_id": "spoofed",
            "team_alias": "spoofed",
        },
        "hidden_params": {},
    }
    asyncio.run(
        logger.async_log_success_event(
            {"standard_logging_object": payload, "litellm_params": litellm_params}, response, None, None
        )
    )

    attrs: Final = dict(exporter.get_finished_spans()[0].attributes or {})
    assert attrs["user.id"] == "u"
    assert attrs["langfuse.trace.metadata.team_id"] == "real-team"
    assert attrs["langfuse.trace.metadata.team_alias"] == "real-alias"
    assert "langfuse.trace.metadata" not in attrs and "langfuse.trace.id" not in attrs


def test_a_request_without_trace_controls_stamps_none_of_them():
    logger, exporter = _logger()

    root_attrs, generation_attrs = _run_named_request(
        logger,
        exporter,
        {"metadata": {"user_api_key_team_id": "t1", "tags": []}, "proxy_server_request": {"headers": {}}},
    )

    caller_only: Final = tuple(attr for attr in TRACE_CONTROL_ATTRS if attr != TRACE_NAME_ATTR)
    assert set(caller_only).isdisjoint(root_attrs)
    assert root_attrs[TRACE_NAME_ATTR] == "litellm-acompletion"
    assert set(TRACE_CONTROL_ATTRS).isdisjoint(generation_attrs)


@pytest.mark.parametrize(
    ("capture", "mappers"),
    [("no_content", ("genai", "langfuse")), ("span_only", ("genai",))],
)
def test_langfuse_root_io_requires_global_or_destination_capture(capture: str, mappers: tuple[str, ...]) -> None:
    logger, exporter = _logger(capture=capture, mappers=mappers)

    _run_request(logger, CHAT_DATA, "acompletion", ModelResponse())
    attrs = _root_attrs(exporter)
    assert INPUT_ATTR not in attrs and OUTPUT_ATTR not in attrs


@pytest.mark.parametrize(
    ("capture", "mappers", "relays_streams"),
    [
        ("span_only", ("genai", "langfuse"), True),
        ("no_content", ("genai", "langfuse"), True),
        ("span_only", ("genai",), False),
    ],
)
def test_langfuse_mapper_relays_streams_for_per_request_content_capture(
    monkeypatch: pytest.MonkeyPatch, capture: str, mappers: tuple[str, ...], relays_streams: bool
) -> None:
    logger, _ = _logger(capture=capture, mappers=mappers)
    monkeypatch.setattr(litellm, "callbacks", [logger])

    assert ProxyLogging._callback_capabilities().has_iterator_override is relays_streams


def test_langfuse_otel_preset_builds_a_logger_that_stamps_the_root(monkeypatch):
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "span_only")
    is_otel_v2_enabled.cache_clear()

    loggers: list = []
    try:
        built = _maybe_construct_otel_v2("langfuse_otel", loggers)
        assert built is not None
        assert _maybe_construct_otel_v2("langfuse_otel", loggers) is built
        root = _start_root(built)
        response = ModelResponse(choices=[Choices(message=Message(role="assistant", content="pong"))])
        asyncio.run(
            built.async_post_call_success_hook(data=CHAT_DATA, user_api_key_dict=UserAPIKeyAuth(), response=response)
        )
        attrs = dict(root.attributes or {})
        assert INPUT_ATTR in attrs and OUTPUT_ATTR in attrs
    finally:
        is_otel_v2_enabled.cache_clear()


def _llm_call_kwargs(optional_params: Mapping[str, object], completion_start: datetime | None) -> dict[str, object]:
    return {
        "standard_logging_object": {
            "litellm_call_id": "call_1",
            "call_type": "acompletion",
            "custom_llm_provider": "openai",
            "model": "gpt-5.4-mini",
            "stream": bool(optional_params.get("stream")),
            "status": "success",
            "completionStartTime": datetime(2026, 10, 9, 12, 0, 9, tzinfo=timezone.utc).timestamp(),
        },
        "litellm_params": {"metadata": {}},
        "optional_params": optional_params,
        "api_call_start_time": datetime(2026, 10, 9, 12, 0, 0, tzinfo=timezone.utc),
        "completion_start_time": completion_start,
    }


def _generation_attrs(kwargs: dict[str, object], *, fail: bool = False) -> Mapping[str, object]:
    logger, exporter = _logger()
    logger.log_pre_api_call(model="gpt-5.4-mini", messages=[], kwargs=kwargs)
    hook: Final = logger.async_log_failure_event if fail else logger.async_log_success_event
    asyncio.run(hook(kwargs, None, None, None))
    (generation,) = [span for span in exporter.get_finished_spans() if span.kind is SpanKind.CLIENT]
    return dict(generation.attributes or {})


@pytest.mark.parametrize(
    "optional_params",
    [
        pytest.param({"stream": True}, id="streamed"),
        pytest.param({}, id="not_streamed_or_pass_through_stream"),
    ],
)
def test_generation_carries_litellms_completion_start_time_like_the_default_emitter(
    optional_params: Mapping[str, object],
) -> None:
    completion_start: Final = datetime(2026, 10, 9, 12, 0, 0, 250000, tzinfo=timezone.utc)

    attrs: Final = _generation_attrs(_llm_call_kwargs(optional_params, completion_start))

    assert datetime.fromisoformat(json.loads(attrs[COMPLETION_START_ATTR])) == completion_start


def test_failed_generation_without_a_first_chunk_has_no_completion_start_time() -> None:
    attrs: Final = _generation_attrs(_llm_call_kwargs({"stream": True}, None), fail=True)

    assert COMPLETION_START_ATTR not in attrs


@pytest.mark.parametrize("room", [0, 1, 2], ids=["full", "one-free", "two-free"])
def test_release_and_version_never_push_an_attribute_off_a_root_span_at_its_limit(room: int) -> None:
    server: Final = {"http.method": "POST", "http.scheme": "http", "http.route": "/v1/chat/completions"}
    cfg: Final = OpenTelemetryV2Config(exporter="in_memory", mapper_names=["genai", "langfuse"])
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider(span_limits=SpanLimits(max_span_attributes=len(server) + 1 + room))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    logger: Final = build_otel_v2_logger(config=cfg, tracer_provider=provider)
    root: Final = provider.get_tracer("server").start_span("POST /v1/chat/completions")
    root.set_attributes(server)
    set_request_root_span(root)

    logger.log_pre_api_call(
        model="gpt-5.4-mini",
        messages=[],
        kwargs={
            "litellm_call_id": "call_1",
            "litellm_params": {
                "metadata": {"trace_name": "checkout", "trace_release": "rel-1", "trace_version": "v-1"}
            },
        },
    )
    root.end()

    stamped: Final = dict(exporter.get_finished_spans()[0].attributes or {})
    assert stamped.items() >= {**server, TRACE_NAME_ATTR: "checkout"}.items()
    assert ("langfuse.release" in stamped, "langfuse.version" in stamped) == (room == 2, room == 2)


@pytest.mark.parametrize(("strip", "expected_types"), [(True, ["text"]), (False, ["text", "image_url"])])
def test_rendered_input_drops_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, expected_types: list[str]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "describe"}, image]}]

    rendered: Final = request_input({"messages": messages})

    assert rendered is not None
    assert [part["type"] for part in json.loads(rendered)[0]["content"]] == expected_types
    assert messages[0]["content"][1] is image


def _mcp_tool_payload() -> dict[str, object]:
    return {
        "call_type": "call_mcp_tool",
        "status": "success",
        "litellm_call_id": "mcp_1",
        "metadata": {
            "mcp_tool_call_metadata": {
                "name": "echo",
                "mcp_server_name": "everything",
                "mcp_session_id": "mcp-proto-sess",
            },
        },
        "hidden_params": {},
    }


def _mcp_list_payload() -> dict[str, object]:
    return {
        "call_type": "list_mcp_tools",
        "status": "success",
        "litellm_call_id": "mcp_list_1",
        "metadata": {"spend_logs_metadata": {"mcp_operation": "list_tools"}},
        "hidden_params": {},
    }


def _run_mcp_request(
    payload: Mapping[str, object],
    metadata: Mapping[str, object],
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    logger, exporter = _logger()
    transport: Final = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    token: Final = otel_context.set_mcp_message_transport_span(transport)
    try:
        asyncio.run(
            logger.async_log_success_event(
                {"standard_logging_object": payload, "litellm_params": {"metadata": metadata}},
                None,
                None,
                None,
            )
        )
    finally:
        otel_context.reset_mcp_message_transport_span(token)
        transport.end()
    mcp_span: Final = next(
        span for span in exporter.get_finished_spans() if span.name != LITELLM_PROXY_REQUEST_SPAN_NAME
    )
    return _root_attrs(exporter), dict(mcp_span.attributes or {})


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_mcp_tool_payload(), id="tools-call"),
        pytest.param(_mcp_list_payload(), id="tools-list"),
    ],
)
@pytest.mark.parametrize(
    ("metadata", "expected_session_id"),
    [
        pytest.param(
            {"session_id": "sess-123", "trace_id": "sess-123", "headers": {"x-litellm-session-id": "sess-123"}},
            "sess-123",
            id="x-litellm-session-id",
        ),
        pytest.param(
            {"headers": {"langfuse_session_id": "sess-langfuse"}},
            "sess-langfuse",
            id="langfuse_session_id",
        ),
        pytest.param(
            {
                "session_id": "from-litellm-header",
                "headers": {"langfuse_session_id": "from-langfuse-header"},
            },
            "from-langfuse-header",
            id="langfuse-header-beats-session_id",
        ),
    ],
)
def test_mcp_spans_and_transport_carry_the_request_session_id(
    payload: Mapping[str, object],
    metadata: Mapping[str, object],
    expected_session_id: str,
) -> None:
    transport_attrs, mcp_attrs = _run_mcp_request(payload, metadata)

    assert transport_attrs["session.id"] == expected_session_id
    assert mcp_attrs["session.id"] == expected_session_id
    if payload.get("call_type") == "call_mcp_tool":
        assert mcp_attrs["mcp.session.id"] == "mcp-proto-sess"


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_mcp_tool_payload(), id="tools-call"),
        pytest.param(_mcp_list_payload(), id="tools-list"),
    ],
)
def test_mcp_spans_without_session_id_omit_session_id(payload: Mapping[str, object]) -> None:
    transport_attrs, mcp_attrs = _run_mcp_request(payload, {"headers": {}})

    assert "session.id" not in transport_attrs
    assert "session.id" not in mcp_attrs
