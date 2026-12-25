import json
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import partial
from itertools import chain
from types import MappingProxyType, SimpleNamespace
from typing import Final, Literal, TypeAlias

import httpx
import prometheus_client
import pytest

from litellm.constants import PROVIDER_REQUEST_ID_HEADERS, RESPONSE_FORMAT_TOOL_NAME
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, loads_json_object
from litellm.litellm_core_utils.litellm_logging import Logging, get_standard_logging_object_payload
from litellm.litellm_core_utils.provider_content_filter import (
    extract_provider_block,
    extract_provider_request_id_from_headers,
    provider_filter_reason,
)
from litellm.litellm_core_utils.streaming_chunk_builder_utils import stream_chunk_builder
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder
from litellm.proxy.spend_tracking.rust_spend_log_rows import (
    encode_row_input,
    spend_log_row_input,
    spendlogs_payload_rust,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import (
    Choices,
    ModelResponse,
    ProviderBlockSource,
    StandardLoggingPayloadStatus,
    StandardLoggingProviderBlock,
    TextChoices,
    TextCompletionResponse,
)

_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
_END: Final = datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
_MODEL: Final = "test-deployment"
_KEYS: Final = frozenset({"response_finish_reason", "provider_block", "provider_request_id"})
_Writer: TypeAlias = Literal["standard", "direct", "ledger", "ledger_direct"]


def _chat(*choices: Choices) -> ModelResponse:
    return ModelResponse(id="completion", model=_MODEL, created=int(_START.timestamp()), choices=list(choices))


def _responses(filtered: bool) -> ResponsesAPIResponse:
    return ResponsesAPIResponse.model_validate(
        {
            "id": "response",
            "created_at": int(_START.timestamp()),
            "output": [],
            "status": "incomplete" if filtered else "completed",
            "incomplete_details": {"reason": "content_filter"} if filtered else None,
        }
    )


def _logging(call_type: str, stream: bool = False) -> Logging:
    return Logging(
        model=_MODEL,
        messages=[],
        stream=stream,
        call_type=call_type,
        start_time=_START,
        litellm_call_id="call",
        function_id="function",
    )


def _fields(record: Mapping[str, object]) -> Mapping[str, object]:
    return {key: record[key] for key in _KEYS if key in record}


def _logs(
    response: object,
    *,
    call_type: str = "acompletion",
    status: StandardLoggingPayloadStatus = "success",
    cache_hit: bool = False,
    bucket: str = "metadata",
    caller: Mapping[str, object] = MappingProxyType({}),
    headers: Mapping[str, str] | None = None,
    logging_obj: Logging | None = None,
    writer: _Writer = "standard",
) -> Mapping[str, object]:
    block: Final = extract_provider_block(response)
    assert provider_filter_reason(response) == (block["reason"] if block is not None else None)
    kwargs: Final[Mapping[str, object]] = {
        "model": _MODEL,
        "litellm_call_id": "call",
        "call_type": call_type,
        "cache_hit": cache_hit,
        "response_headers": headers,
        "litellm_params": {bucket: {**caller, "status": status}},
    }
    payload: Final = get_standard_logging_object_payload(
        kwargs=dict(kwargs),
        init_response_obj=response,
        start_time=_START,
        end_time=_END,
        logging_obj=logging_obj or _logging(call_type),
        status=status,
    )
    assert payload is not None
    logged: Final = _fields(payload)
    expected: Final = loads_json_object(json.dumps(logged))
    row_kwargs: Final = {
        **kwargs,
        "standard_logging_object": None if writer in ("direct", "ledger_direct") else payload,
    }
    row: Final = (
        spendlogs_payload_rust(row_kwargs, response, _START, _END, None)
        if writer in ("ledger", "ledger_direct")
        else get_logging_payload(row_kwargs, response, _START, _END)
    )
    metadata: Final = loads_json_object(row["metadata"])
    assert metadata is not None
    assert _fields(metadata) == expected
    return logged


def _expected(
    reason: str,
    native: str | None,
    *,
    source: ProviderBlockSource = "provider_safety_filter",
    finish: str = "content_filter",
    indices: tuple[int, ...] = (0,),
) -> StandardLoggingProviderBlock:
    return StandardLoggingProviderBlock(
        source=source,
        reason=reason,
        finish_reason=finish,
        native_finish_reason=native,
        choice_index=indices[0] if indices else None,
        filtered_choice_indices=indices,
    )


@pytest.mark.parametrize(
    "response",
    (
        _chat(Choices(finish_reason="stop")),
        _chat(Choices(finish_reason="length")),
        _chat(Choices(finish_reason="tool_calls")),
        _responses(False),
        {"incomplete_details": {"reason": "max_output_tokens"}},
        {"stop_reason": "end_turn"},
        {"choices": [], "stop_reason": "refusal"},
        None,
    ),
)
@pytest.mark.parametrize("writer", ("standard", "direct"))
def test_unfiltered_responses_omit_all_block_fields(response: object, writer: _Writer) -> None:
    assert extract_provider_block(response) is None
    assert _logs(response, headers={"request-id": "ordinary"}, writer=writer) == {}


@pytest.mark.parametrize(
    ("status", "cache_hit", "call_type"),
    (
        ("failure", False, "aresponses"),
        ("success", True, "aresponses"),
        ("success", False, "aget_responses"),
    ),
)
@pytest.mark.parametrize("writer", ("standard", "direct", "ledger_direct"))
def test_non_billable_replays_and_failures_omit_blocks(
    status: StandardLoggingPayloadStatus, cache_hit: bool, call_type: str, writer: _Writer
) -> None:
    assert _logs(_responses(True), status=status, cache_hit=cache_hit, call_type=call_type, writer=writer) == {}


@pytest.mark.parametrize("writer", ("standard", "direct", "ledger_direct"))
def test_hidden_cache_marker_suppresses_replayed_blocks(writer: _Writer) -> None:
    response: Final = _chat(Choices(finish_reason="content_filter"))
    response.hidden_params = {"cache_hit": True}
    assert _logs(response, writer=writer) == {}


@pytest.mark.parametrize(
    ("response", "expected"),
    (
        (_chat(Choices(finish_reason="content_filter")), _expected("content_filter", None)),
        (
            TextCompletionResponse(choices=[TextChoices(finish_reason="content_filter")]),
            _expected("content_filter", None),
        ),
        (_chat(Choices(finish_reason="refusal")), _expected("refusal", "refusal")),
        ({"stop_reason": "refusal"}, _expected("refusal", "refusal", indices=())),
        (_responses(True), _expected("content_filter", None, indices=())),
        ({"incomplete_details": {"reason": "content_filter"}}, _expected("content_filter", None, indices=())),
        (
            _chat(Choices(finish_reason="content_filter", provider_specific_fields={"block_reason": "MODEL_ARMOR"})),
            _expected("MODEL_ARMOR", "MODEL_ARMOR", source="provider_guardrail"),
        ),
        (
            _chat(
                Choices(finish_reason="content_filter", provider_specific_fields={"block_reason": "PROHIBITED_CONTENT"})
            ),
            _expected("PROHIBITED_CONTENT", "PROHIBITED_CONTENT"),
        ),
        (
            _chat(Choices(finish_reason="tool_calls", provider_specific_fields={"native_finish_reason": "SAFETY"})),
            _expected("SAFETY", "SAFETY", finish="tool_calls"),
        ),
        (
            _chat(Choices(finish_reason="content_filter", provider_specific_fields={"block_reason": "unknown"})),
            _expected("content_filter", "unknown"),
        ),
        (
            _chat(Choices(finish_reason="content_filter", provider_specific_fields={"block_reason": ["SAFETY"]})),
            _expected("content_filter", None),
        ),
        (
            _chat(Choices(finish_reason="stop"), Choices(index=1, finish_reason="SPII")),
            _expected("SPII", "SPII", indices=(1,)),
        ),
        (
            _chat(Choices(finish_reason="SAFETY"), Choices(index=1, finish_reason="SPII")),
            _expected("SAFETY", "SAFETY", indices=(0, 1)),
        ),
        (
            {
                "choices": [
                    {
                        "index": 7,
                        "provider_specific_fields": {"block_reason": "SPII", "native_finish_reason": "MODEL_ARMOR"},
                    },
                    {"index": False, "finish_reason": "content_filter"},
                    {"index": "invalid", "finish_reason": "SAFETY"},
                ]
            },
            _expected("SPII", "MODEL_ARMOR", source="provider_guardrail", indices=(7, 1, 2)),
        ),
    ),
)
def test_first_filtered_choice_supplies_the_reason_and_all_filtered_indices_are_logged(
    response: object, expected: StandardLoggingProviderBlock
) -> None:
    assert extract_provider_block(response) == expected
    assert _logs(response) == {"response_finish_reason": expected["finish_reason"], "provider_block": expected}


@pytest.mark.parametrize("guardrail", ("MODEL_ARMOR", "guardrail_intervened"))
def test_later_guardrail_sets_source_without_replacing_first_filtered_choice(guardrail: str) -> None:
    response: Final = _chat(
        Choices(index=0, finish_reason="content_filter"),
        Choices(index=1, finish_reason="content_filter", provider_specific_fields={"block_reason": guardrail}),
    )
    assert extract_provider_block(response) == _expected(
        "content_filter", None, source="provider_guardrail", indices=(0, 1)
    )


@pytest.mark.parametrize(
    ("response", "expected"),
    (
        (SimpleNamespace(stop_reason="refusal"), _expected("refusal", "refusal", indices=())),
        (
            SimpleNamespace(incomplete_details=SimpleNamespace(reason="content_filter")),
            _expected("content_filter", None, indices=()),
        ),
        (SimpleNamespace(stop_reason="end_turn"), None),
        (object(), None),
        (42, None),
    ),
)
def test_provider_block_from_response_attributes(
    response: object, expected: StandardLoggingProviderBlock | None
) -> None:
    assert extract_provider_block(response) == expected


async def _filtered_counts(response: ModelResponse) -> tuple[tuple[str, float], ...]:
    registry: Final = prometheus_client.CollectorRegistry()
    with pytest.MonkeyPatch.context() as patch:
        for metric in (prometheus_client.Counter, prometheus_client.Gauge, prometheus_client.Histogram):
            patch.setattr(prometheus_client, metric.__name__, partial(metric, registry=registry))
        logger: Final = PrometheusLogger()

    kwargs: Final = {
        "model": _MODEL,
        "call_type": "acompletion",
        "custom_llm_provider": "anthropic",
        "cache_hit": False,
        "litellm_params": {"metadata": {}},
        "start_time": _START,
        "end_time": _END,
    }
    payload: Final = get_standard_logging_object_payload(
        kwargs=kwargs,
        init_response_obj=response,
        start_time=_START,
        end_time=_END,
        logging_obj=_logging("acompletion"),
        status="success",
    )
    assert payload is not None
    await logger.async_log_success_event({**kwargs, "standard_logging_object": payload}, response, _START, _END)
    samples: Final = chain.from_iterable(family.samples for family in registry.collect())
    return tuple(
        (sample.labels["reason"], sample.value)
        for sample in samples
        if sample.name == "litellm_provider_filtered_responses_total"
    )


@pytest.mark.asyncio
async def test_prometheus_does_not_count_a_block_replayed_from_the_hidden_cache() -> None:
    response: Final = _chat(Choices(finish_reason="content_filter"))
    assert await _filtered_counts(response) == (("content_filter", 1),)
    response.hidden_params = {"cache_hit": True}
    assert await _filtered_counts(response) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(("json_mode", "finish"), ((False, "content_filter"), (True, "stop")))
async def test_anthropic_message_refusal_reaches_logs_and_prometheus(json_mode: bool, finish: str) -> None:
    tool: Final = {"type": "tool_use", "id": "tool", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {"answer": "Hello"}}
    response: Final = AnthropicConfig().transform_response(
        model=_MODEL,
        raw_response=httpx.Response(
            200,
            json={
                "id": "message",
                "type": "message",
                "model": _MODEL,
                "role": "assistant",
                "stop_reason": "refusal",
                "content": [tool] if json_mode else [{"type": "text", "text": "Declined"}],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        ),
        model_response=ModelResponse(),
        logging_obj=_logging("completion"),
        request_data={},
        messages=[],
        optional_params={"tools": [{"name": RESPONSE_FORMAT_TOOL_NAME, "input_schema": {"type": "object"}}]}
        if json_mode
        else {},
        litellm_params={},
        encoding=None,
        json_mode=json_mode,
    )
    assert _logs(response) == {
        "response_finish_reason": finish,
        "provider_block": _expected("refusal", "refusal", finish=finish),
    }
    assert await _filtered_counts(response) == (("refusal", 1),)


def _converse(stop_reason: str, stream: bool) -> ModelResponse:
    usage: Final = {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6}
    if stream:
        decoder: Final = AWSEventStreamDecoder(model=_MODEL)
        response: Final = stream_chunk_builder(
            chunks=[
                decoder.converse_chunk_parser({"delta": {"text": "test"}}),
                decoder.converse_chunk_parser({"stopReason": stop_reason}),
                decoder.converse_chunk_parser({"usage": usage}),
            ],
            messages=[],
        )
        assert isinstance(response, ModelResponse)
        return response
    return AmazonConverseConfig().transform_response(
        model=_MODEL,
        raw_response=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "test"}]}},
                "stopReason": stop_reason,
                "usage": usage,
            },
        ),
        model_response=ModelResponse(),
        logging_obj=_logging("completion"),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize(
    ("reason", "source"),
    (("content_filtered", "provider_safety_filter"), ("guardrail_intervened", "provider_guardrail")),
)
def test_converse_preserves_the_native_block_across_translation(
    stream: bool, reason: str, source: ProviderBlockSource
) -> None:
    response: Final = _converse(reason, stream)
    assert _logs(response) == {
        "response_finish_reason": "content_filter",
        "provider_block": _expected(reason, reason, source=source),
    }


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("reason", ("end_turn", "tool_use", "max_tokens"))
def test_ordinary_converse_stops_do_not_add_native_fields(reason: str, stream: bool) -> None:
    response: Final = _converse(reason, stream)
    fields: Final = as_str_mapping(attribute_or_none(response.choices[0], "provider_specific_fields"))
    assert "native_finish_reason" not in (fields or {})
    assert _logs(response) == {}


@pytest.mark.parametrize("writer", ("standard", "direct"))
@pytest.mark.parametrize(
    ("field", "name"),
    (("additional_headers", "llm_provider-x-amzn-requestid"), ("headers", "x-amzn-requestid")),
)
def test_blocked_request_keeps_the_hidden_provider_id(field: str, name: str, writer: _Writer) -> None:
    response: Final = _chat(Choices(finish_reason="content_filter"))
    response.hidden_params = {field: {name: "bedrock-request"}}
    assert _logs(response, writer=writer)["provider_request_id"] == "bedrock-request"


@pytest.mark.parametrize("writer", ("standard", "direct", "ledger_direct"))
@pytest.mark.parametrize(
    ("field", "name"), (("headers", "Request-ID"), ("additional_headers", "llm_provider-request-id"))
)
def test_dict_response_keeps_the_hidden_provider_id(field: str, name: str, writer: _Writer) -> None:
    response: Final = {"stop_reason": "refusal", "_hidden_params": {field: {name: "message-request"}}}
    assert _logs(response, writer=writer)["provider_request_id"] == "message-request"


def test_streaming_messages_uses_the_raw_headers_recorded_on_the_logger() -> None:
    logger: Final = _logging("anthropic_messages", stream=True)
    logger.update_environment_variables(
        litellm_params={}, optional_params={}, response_headers={"Request-ID": "message"}
    )
    logged: Final = _logs({"stop_reason": "refusal"}, call_type="anthropic_messages", logging_obj=logger)
    assert logged["provider_request_id"] == "message"


@pytest.mark.parametrize("name", PROVIDER_REQUEST_ID_HEADERS)
def test_request_id_accepts_bare_and_prefixed_headers_case_insensitively(name: str) -> None:
    assert extract_provider_request_id_from_headers({name.upper(): " bare "}) == "bare"
    assert extract_provider_request_id_from_headers({f"LLM_PROVIDER-{name.upper()}": " wrapped "}) == "wrapped"


def test_header_priority_precedes_source_order_and_skips_invalid_ids() -> None:
    first, second, *_ = PROVIDER_REQUEST_ID_HEADERS
    chosen: Final = extract_provider_request_id_from_headers(
        None, {first: "  ", second: "lower"}, {first: 42, None: "invalid"}, {f"llm_provider-{first}": " higher "}
    )
    assert chosen == "higher"
    assert extract_provider_request_id_from_headers({first: []}, {second: " "}) is None


@pytest.mark.parametrize("bucket", ("metadata", "litellm_metadata"))
@pytest.mark.parametrize("writer", ("standard", "direct", "ledger", "ledger_direct"))
def test_caller_metadata_cannot_forge_or_replace_a_provider_block(bucket: str, writer: _Writer) -> None:
    caller: Final = {
        "provider_block": {"reason": "refusal"},
        "response_finish_reason": "stop",
        "provider_request_id": "caller",
    }
    normal: Final = _chat(Choices(finish_reason="stop"))
    assert _logs(normal, bucket=bucket, caller=caller, writer=writer) == {}
    blocked: Final = _chat(Choices(finish_reason="SAFETY"))
    assert "provider_request_id" not in _logs(blocked, bucket=bucket, caller=caller, writer=writer)
    assert _logs(blocked, bucket=bucket, caller=caller, headers={"x-request-id": "server"}, writer=writer) == {
        "provider_block": _expected("SAFETY", "SAFETY"),
        "response_finish_reason": "content_filter",
        "provider_request_id": "server",
    }


@pytest.mark.parametrize(
    "payload",
    (
        {
            "response_finish_reason": "content_filter",
            "provider_block": _expected("SAFETY", "SAFETY", indices=(1, 3)),
            "provider_request_id": "snapshot",
        },
        {},
        None,
    ),
    ids=("blocked-snapshot", "empty-snapshot", "no-snapshot"),
)
def test_rust_input_projects_only_the_authoritative_block_fields(payload: Mapping[str, object] | None) -> None:
    row_input: Final = spend_log_row_input(
        kwargs={
            "call_type": "acompletion",
            "standard_logging_object": payload,
            "response_headers": {"request-id": "direct"},
        },
        response_obj={"id": "message", "stop_reason": "refusal"},
        start_time=_START,
        end_time=_END,
        llm_router=None,
        now=_END.timestamp(),
        fallback_session_id="session",
    )
    projected: Final = loads_json_object(encode_row_input(row_input))
    assert projected is not None
    expected_snapshot: Final = loads_json_object(json.dumps(payload)) if payload is not None else None
    assert projected["standard_logging_object"] == expected_snapshot
    snapshotless: Final = {key: value for key, value in projected.items() if key.startswith("snapshotless_")}
    expected: Final = (
        {
            "snapshotless_response_finish_reason": "content_filter",
            "snapshotless_provider_block": {
                "source": "provider_safety_filter",
                "reason": "refusal",
                "finish_reason": "content_filter",
                "native_finish_reason": "refusal",
                "choice_index": None,
                "filtered_choice_indices": [],
            },
            "snapshotless_provider_request_id": "direct",
        }
        if payload is None
        else {}
    )
    assert snapshotless == {"snapshotless_cost_breakdown": None, **expected}
