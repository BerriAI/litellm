"""
Regression tests for the Datadog LLM Observability payload schema (issue #35786).

Datadog renders tool calls, tool results and prompt-cache savings only from the fields its
own schema names. These assert on the payload `create_llm_obs_payload` actually hands the
intake, so a regression that moves data back into `meta.metadata` fails here.

Fixtures mirror what a live proxy run recorded on the callback, including the provider
spelling of prompt-cache counts (`prompt_tokens_details.cached_tokens`).
"""

import asyncio
import contextvars
import gc
import json
import math
import os
import queue
import threading
import uuid
from collections.abc import Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Final, TypeVar
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.integrations.datadog.datadog_llm_obs import DataDogLLMObsLogger
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import StandardLoggingGuardrailInformation

TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

ASSISTANT_TOOL_CALL: dict[str, Any] = {
    "id": "call_abc123",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"Paris","unit":"c"}'},
}


@pytest.fixture
def logger() -> DataDogLLMObsLogger:
    with patch.dict(os.environ, {"DD_API_KEY": "k", "DD_SITE": "us5.datadoghq.com"}, clear=True):
        with patch("asyncio.create_task"):
            return DataDogLLMObsLogger()


NOT_GIVEN: Any = object()


def build_payload(
    messages: Any = NOT_GIVEN,
    response_message: dict[str, Any] | None = None,
    usage_object: dict[str, Any] | None = None,
    model_parameters: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    model_group: str | None = None,
    prompt_tokens: int = 4447,
) -> dict[str, Any]:
    standard_logging_metadata: dict[str, Any] = {
        **(metadata or {}),
        **({"usage_object": usage_object} if usage_object is not None else {}),
    }
    return {
        "standard_logging_object": {
            "call_type": "acompletion",
            "messages": [{"role": "user", "content": "hi"}] if messages is NOT_GIVEN else messages,
            "response": {"choices": [{"message": response_message or {"role": "assistant", "content": "hello"}}]},
            "model_parameters": model_parameters or {},
            "metadata": standard_logging_metadata,
            "model_group": model_group,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 507,
            "total_tokens": prompt_tokens + 507,
            "response_cost": 0.02,
            "status": "success",
        },
        "litellm_params": {"metadata": {}},
    }


def build(logger: DataDogLLMObsLogger, **kwargs: Any) -> dict[str, Any]:
    """Build a span and read it back as the JSON the intake receives, not as Python objects."""
    start = datetime(2026, 9, 1, 12, 0, 0)
    payload = logger.create_llm_obs_payload(build_payload(**kwargs), start, start + timedelta(seconds=2))
    return json.loads(safe_dumps(payload))


def test_dd_tags_reach_the_span_without_a_second_value_for_its_cost_keys(logger: DataDogLLMObsLogger) -> None:
    dd_tags: Final = "team:platform,user:shared,model_group:default,cost_center:engineering"
    with patch.dict(os.environ, {"DD_TAGS": dd_tags}):
        payload: Final = build(logger, metadata={"user_api_key_user_id": "alice"}, model_group="gpt")

    keys: Final = ("team:", "user:", "model_group:", "cost_center:")
    assert sorted(tag for tag in payload["tags"] if tag.startswith(keys)) == [
        "cost_center:engineering",
        "model_group:gpt",
        "team:platform",
        "user:alice",
    ]


@pytest.mark.asyncio
async def test_batch_tags_leave_dd_tags_to_each_span(logger: DataDogLLMObsLogger) -> None:
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    accepted: Final = httpx.Response(202, request=httpx.Request("POST", "https://intake.example"))
    with (
        patch.dict(os.environ, {"DD_TAGS": "team:platform"}),
        patch.object(logger.async_client, "post", AsyncMock(return_value=accepted)) as post,
    ):
        request: Final = build_payload(metadata={"user_api_key_team_alias": "payments"})
        logger.log_queue.append(logger.create_llm_obs_payload(request, start, start + timedelta(seconds=2)))
        await logger.async_send_batch()

    attributes: Final = json.loads(post.await_args.kwargs["content"])["data"]["attributes"]
    assert [tag for tag in [*attributes["tags"], *attributes["spans"][0]["tags"]] if tag.startswith("team:")] == [
        "team:payments"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("number", [15 * 10**307, -(15 * 10**307), 2**63], ids=["near-float-max", "near-float-min", "64-bit"])
async def test_a_metadata_number_the_intake_reads_reaches_the_batch_body_unchanged(
    logger: DataDogLLMObsLogger, number: int
) -> None:
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    accepted: Final = httpx.Response(202, request=httpx.Request("POST", "https://intake.example"))
    with patch.object(logger.async_client, "post", AsyncMock(return_value=accepted)) as post:
        logger.log_queue.append(
            logger.create_llm_obs_payload(build_payload(metadata={"order_ref": number}), start, start + timedelta(seconds=2))
        )
        await logger.async_send_batch()

    span: Final = json.loads(post.await_args.kwargs["content"])["data"]["attributes"]["spans"][0]
    assert span["meta"]["metadata"]["order_ref"] == number


def _refuse_constant(constant: str) -> float:
    raise ValueError(f"the intake refuses {constant}")


def _json_numbers(value: object) -> Iterator[float]:
    if isinstance(value, float):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _json_numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_numbers(item)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "number",
    [float("nan"), float("inf"), float("-inf"), 10**400, -(10**400)],
    ids=["nan", "infinity", "negative-infinity", "integer-past-float-range", "negative-integer-past-float-range"],
)
async def test_a_metadata_number_the_intake_cannot_read_never_reaches_the_batch_body(
    logger: DataDogLLMObsLogger, number: float
) -> None:
    """The intake refuses the whole batch over one span holding NaN, Infinity, or a number past the float range."""
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    accepted: Final = httpx.Response(202, request=httpx.Request("POST", "https://intake.example"))
    with patch.object(logger.async_client, "post", AsyncMock(return_value=accepted)) as post:
        for metadata in ({"order_ref": number}, {}):
            logger.log_queue.append(
                logger.create_llm_obs_payload(build_payload(metadata=metadata), start, start + timedelta(seconds=2))
            )
        await logger.async_send_batch()

    body: Final = json.loads(post.await_args.kwargs["content"], parse_constant=_refuse_constant, parse_int=float)
    assert all(math.isfinite(value) for value in _json_numbers(body))
    assert len(body["data"]["attributes"]["spans"]) == 2


@pytest.mark.parametrize(
    ("litellm_params", "expected"),
    [
        ({"litellm_session_id": "conversation-1", "metadata": {}}, {"session_id": "conversation-1"}),
        ({"metadata": {"session_id": "conversation-1"}}, {"session_id": "conversation-1"}),
        ({"metadata": {}}, {}),
        ({"litellm_session_id": "", "metadata": {}}, {}),
        (get_litellm_params(metadata={"trace_id": "trace-1"}), {}),
    ],
    ids=["request-session", "metadata-session", "no-session", "empty-session", "trace-id-only"],
)
def test_a_span_carries_the_session_id_only_when_the_request_has_one(
    logger: DataDogLLMObsLogger, litellm_params: dict[str, object], expected: dict[str, str]
) -> None:
    kwargs: Final = {**build_payload(), "litellm_params": litellm_params}
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    span: Final = json.loads(safe_dumps(logger.create_llm_obs_payload(kwargs, start, start + timedelta(seconds=2))))

    assert {key: value for key, value in span.items() if key == "session_id"} == expected


def _span_for_request(
    logger: DataDogLLMObsLogger,
    metadata: dict[str, object],
    trace_id: object = "trace-1",
    litellm_trace_id: str | None = None,
    call_type: str = "acompletion",
) -> dict[str, Any]:
    payload: Final = build_payload()
    kwargs: Final = {
        **payload,
        "standard_logging_object": {**payload["standard_logging_object"], "trace_id": trace_id, "call_type": call_type},
        "litellm_params": {"metadata": metadata},
        **({"litellm_trace_id": litellm_trace_id} if litellm_trace_id is not None else {}),
    }
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    return json.loads(safe_dumps(logger.create_llm_obs_payload(kwargs, start, start + timedelta(seconds=2))))


def _is_uuid(value: object) -> bool:
    try:
        _ = uuid.UUID(str(value))
    except ValueError:
        return False
    return True


@pytest.mark.parametrize(
    "span_id",
    [["a"], {"a": 1}, True, 1.5, 10**5000, "", "\x00", None],
    ids=["list", "dict", "bool", "float", "integer-too-long-for-text", "empty-string", "nul-only", "null"],
)
def test_a_caller_span_id_datadog_would_refuse_is_replaced_with_a_minted_one(
    logger: DataDogLLMObsLogger, span_id: object
) -> None:
    """The intake answers 400 and drops every span in the batch when one span_id is not a non-empty string."""
    assert _is_uuid(_span_for_request(logger, {"span_id": span_id})["span_id"])


@pytest.mark.parametrize("name", [5, ["a"], "", "\x00", None], ids=["int", "list", "empty-string", "nul-only", "null"])
def test_a_caller_span_name_datadog_would_refuse_falls_back_to_the_default_name(
    logger: DataDogLLMObsLogger, name: object
) -> None:
    assert _span_for_request(logger, {"name": name})["name"] == "litellm_llm_call"


CALLER_SPAN_UUID: Final = uuid.UUID("3f2b8c1e-5d4a-4b6f-9e21-7a0c8d9e1f23")
CALLER_NAME_UUID: Final = uuid.UUID("9b1d2e3f-4a5b-4c6d-8e7f-0a1b2c3d4e5f")


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"span_id": "caller-span-7", "name": "checkout-agent"}, ("caller-span-7", "checkout-agent")),
        ({"span_id": 8675309, "name": "checkout-agent"}, ("8675309", "checkout-agent")),
        ({"span_id": CALLER_SPAN_UUID, "name": CALLER_NAME_UUID}, (str(CALLER_SPAN_UUID), str(CALLER_NAME_UUID))),
        ({"span_id": "caller\x00span", "name": " "}, ("callerspan", " ")),
    ],
    ids=["text", "ddtrace-integer-span-id", "uuid-object", "text-around-nul-and-whitespace"],
)
def test_a_caller_span_id_and_name_the_intake_takes_reach_the_span_as_sent(
    logger: DataDogLLMObsLogger, metadata: dict[str, object], expected: tuple[str, str]
) -> None:
    span: Final = _span_for_request(logger, metadata)

    assert (span["span_id"], span["name"]) == expected


@pytest.mark.parametrize(
    "parent_id", [0, "", "\x00\x00", 10**5000, None], ids=["zero", "empty-string", "nul-only", "integer-too-long", "null"]
)
def test_a_caller_parent_id_that_names_no_parent_leaves_the_span_a_root(
    logger: DataDogLLMObsLogger, parent_id: object
) -> None:
    assert _span_for_request(logger, {"parent_id": parent_id})["parent_id"] == "undefined"


@pytest.mark.parametrize(
    ("parent_id", "expected"),
    [("caller-span-7", "caller-span-7"), (8675309, "8675309"), (True, "True"), (1.5, "1.5"), (["a"], "['a']")],
    ids=["text", "integer", "bool", "float", "list"],
)
def test_a_caller_parent_id_reaches_the_span_as_its_text(
    logger: DataDogLLMObsLogger, parent_id: object, expected: str
) -> None:
    assert _span_for_request(logger, {"parent_id": parent_id})["parent_id"] == expected


@pytest.mark.parametrize("caller_id", [8675309, "caller-span-7"], ids=["integer", "text"])
def test_a_child_names_its_parent_by_the_same_id_the_parent_span_carries(
    logger: DataDogLLMObsLogger, caller_id: object
) -> None:
    parent: Final = _span_for_request(logger, {"span_id": caller_id})
    child: Final = _span_for_request(logger, {"parent_id": caller_id})

    assert child["parent_id"] == parent["span_id"]


@pytest.mark.parametrize("trace_id", ["\x00", "", None], ids=["nul-only", "empty-string", "null"])
def test_a_trace_id_datadog_would_refuse_is_replaced_with_a_minted_one_everywhere_on_the_span(
    logger: DataDogLLMObsLogger, trace_id: object
) -> None:
    span: Final = _span_for_request(logger, {}, trace_id=trace_id)

    assert _is_uuid(span["trace_id"])
    assert span["meta"]["metadata"]["trace_id"] == span["trace_id"]


def test_a_trace_id_datadog_would_refuse_falls_back_to_the_requests_litellm_trace_id(
    logger: DataDogLLMObsLogger,
) -> None:
    span: Final = _span_for_request(logger, {}, trace_id="\x00", litellm_trace_id="request-trace-7")

    assert (span["trace_id"], span["meta"]["metadata"]["trace_id"]) == ("request-trace-7", "request-trace-7")


@pytest.mark.parametrize(("parent_id", "kind"), [("\x00", "llm"), ("caller-span-7", "embedding")], ids=["nul-only", "text"])
def test_an_embedding_span_is_an_embedding_child_only_under_a_parent_the_intake_takes(
    logger: DataDogLLMObsLogger, parent_id: str, kind: str
) -> None:
    assert _span_for_request(logger, {"parent_id": parent_id}, call_type="aembedding")["meta"]["kind"] == kind


def test_a_request_trace_id_reaches_the_span(logger: DataDogLLMObsLogger) -> None:
    assert _span_for_request(logger, {}, trace_id="trace-1")["trace_id"] == "trace-1"


@pytest.mark.parametrize("choices", [["hello"], [None], [], "hello"], ids=["text", "null", "empty", "not-a-list"])
def test_a_response_without_a_readable_first_choice_ships_a_span_with_no_output_messages(
    logger: DataDogLLMObsLogger, choices: object
) -> None:
    kwargs: Final = build_payload()
    kwargs["standard_logging_object"]["response"] = {"choices": choices}
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    span: Final = json.loads(safe_dumps(logger.create_llm_obs_payload(kwargs, start, start + timedelta(seconds=2))))

    assert span["meta"]["output"]["messages"] == []
    assert span["meta"]["input"]["messages"] == [{"role": "user", "content": "hi"}]


def test_output_tool_calls_use_the_datadog_tool_call_schema(logger: DataDogLLMObsLogger) -> None:
    """Datadog reads name/arguments/tool_id off the tool call; OpenAI nests them under `function`."""
    payload = build(
        logger,
        response_message={"role": "assistant", "content": None, "tool_calls": [ASSISTANT_TOOL_CALL]},
    )

    message = payload["meta"]["output"]["messages"][0]
    assert message["tool_calls"] == [
        {
            "name": "get_weather",
            "arguments": {"city": "Paris", "unit": "c"},
            "tool_id": "call_abc123",
            "type": "function",
        }
    ]
    assert "function" not in message["tool_calls"][0]


def test_claude_server_tool_calls_are_reported_before_client_tool_calls(logger: DataDogLLMObsLogger) -> None:
    payload: Final = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [ASSISTANT_TOOL_CALL],
            "provider_specific_fields": {
                "server_tool_calls": [
                    {
                        "id": "srvtoolu_01Search",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "paris weather"}'},
                    }
                ]
            },
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"] == [
        {
            "name": "web_search",
            "arguments": {"query": "paris weather"},
            "tool_id": "srvtoolu_01Search",
            "type": "function",
        },
        {
            "name": "get_weather",
            "arguments": {"city": "Paris", "unit": "c"},
            "tool_id": "call_abc123",
            "type": "function",
        },
    ]


def test_tool_call_identifiers_that_are_not_strings_are_blanked_not_stringified(logger: DataDogLLMObsLogger) -> None:
    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": {"nested": "call_1"}, "type": 7, "function": {"name": ["get_weather"], "arguments": "{}"}}
            ],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"] == [
        {"name": "", "arguments": {}, "tool_id": "", "type": ""}
    ]


def test_tool_calls_are_not_duplicated_into_metadata(logger: DataDogLLMObsLogger) -> None:
    """The flat `output_tool_calls.*` keys were a second copy of a fact that now has its own field."""
    payload = build(
        logger,
        response_message={"role": "assistant", "content": None, "tool_calls": [ASSISTANT_TOOL_CALL]},
    )

    assert [key for key in payload["meta"]["metadata"] if "tool_calls." in key] == []


def test_tool_result_message_links_back_to_its_tool_call(logger: DataDogLLMObsLogger) -> None:
    """Datadog pairs a result with its call through tool_id, and names the tool from the call."""
    payload = build(
        logger,
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [ASSISTANT_TOOL_CALL]},
            {"role": "tool", "tool_call_id": "call_abc123", "content": '{"temp_c": 18}'},
        ],
    )

    tool_message = payload["meta"]["input"]["messages"][2]
    assert tool_message["tool_results"] == [
        {"name": "get_weather", "result": '{"temp_c": 18}', "tool_id": "call_abc123", "type": "function"}
    ]


def test_tool_result_without_a_matching_call_still_reports_its_id(logger: DataDogLLMObsLogger) -> None:
    """A truncated conversation loses the call, so the name is unknown but the link must survive."""
    payload = build(
        logger,
        messages=[{"role": "tool", "tool_call_id": "call_orphan", "content": "42"}],
    )

    assert payload["meta"]["input"]["messages"][0]["tool_results"] == [
        {"name": "", "result": "42", "tool_id": "call_orphan", "type": "function"}
    ]


def test_cache_tokens_are_reported_as_span_metrics(logger: DataDogLLMObsLogger) -> None:
    """
    Datadog charts cache savings from span metrics; nested usage_object is not read for it.

    litellm's normalized prompt count includes both cache categories, so the three cache
    metrics must partition input_tokens: read + write + non_cached == input.
    """
    payload = build(
        logger,
        usage_object={"prompt_tokens_details": {"cached_tokens": 4300, "cache_write_tokens": 95}},
    )

    metrics = payload["metrics"]
    assert metrics["cache_read_input_tokens"] == 4300.0
    assert metrics["cache_write_input_tokens"] == 95.0
    assert metrics["non_cached_input_tokens"] == 4447.0 - 4300.0 - 95.0
    assert (
        metrics["cache_read_input_tokens"] + metrics["cache_write_input_tokens"] + metrics["non_cached_input_tokens"]
        == metrics["input_tokens"]
    )


def test_cache_write_tokens_are_not_counted_as_non_cached(logger: DataDogLLMObsLogger) -> None:
    """A cache-priming request must not report its primed prefix as full-price uncached input."""
    payload = build(logger, usage_object={"prompt_tokens_details": {"cache_write_tokens": 4000}})

    assert payload["metrics"]["cache_write_input_tokens"] == 4000.0
    assert payload["metrics"]["non_cached_input_tokens"] == 4447.0 - 4000.0
    assert "cache_read_input_tokens" not in payload["metrics"]


def test_a_fully_cached_request_reports_a_zero_non_cached_count(logger: DataDogLLMObsLogger) -> None:
    """Zero residual is real data: everything was served from cache. Inconsistent counts clamp to it."""
    payload = build(
        logger,
        usage_object={"prompt_tokens_details": {"cached_tokens": 4352, "cache_write_tokens": 95}},
    )

    assert payload["metrics"]["non_cached_input_tokens"] == 0.0


def test_anthropic_top_level_cache_keys_are_read(logger: DataDogLLMObsLogger) -> None:
    """A raw Anthropic usage dict records the counts top level, not under prompt_tokens_details."""
    payload = build(
        logger,
        usage_object={"cache_read_input_tokens": 4300, "cache_creation_input_tokens": 95},
    )

    metrics = payload["metrics"]
    assert metrics["cache_read_input_tokens"] == 4300.0
    assert metrics["cache_write_input_tokens"] == 95.0
    assert metrics["non_cached_input_tokens"] == 4447.0 - 4300.0 - 95.0


def test_cache_metrics_come_from_the_normalized_field_not_the_anthropic_one(logger: DataDogLLMObsLogger) -> None:
    """
    litellm normalizes every provider's cache counters into prompt_tokens_details.

    A real cached request from a non-Anthropic provider carries only `cached_tokens`, so
    reading the Anthropic-specific `cache_read_input_tokens` key reports nothing for it.
    """
    payload = build(
        logger,
        usage_object={"prompt_tokens_details": {"audio_tokens": None, "cached_tokens": 4096}},
        prompt_tokens=4335,
    )

    assert payload["metrics"]["cache_read_input_tokens"] == 4096.0
    assert payload["metrics"]["non_cached_input_tokens"] == 4335.0 - 4096.0


@pytest.mark.parametrize(
    "usage_object",
    [
        {"prompt_tokens_details": {"cache_write_tokens": 95}},
        {"prompt_tokens_details": {"cache_creation_tokens": 95}},
        {"cache_creation_input_tokens": 95},
    ],
)
def test_every_spelling_of_cache_write_tokens_is_read(
    logger: DataDogLLMObsLogger, usage_object: dict[str, Any]
) -> None:
    """A raw usage dict that bypassed litellm's normalizer can carry any provider's spelling."""
    payload = build(logger, usage_object=usage_object)

    assert payload["metrics"]["cache_write_input_tokens"] == 95.0


def test_a_cache_read_does_not_emit_a_zero_cache_write(logger: DataDogLLMObsLogger) -> None:
    """A zero write on every cache-read span would drag Datadog's cache-write average to nothing."""
    payload = build(logger, usage_object={"prompt_tokens_details": {"cached_tokens": 4096}})

    assert payload["metrics"]["cache_read_input_tokens"] == 4096.0
    assert "cache_write_input_tokens" not in payload["metrics"]


def test_no_cache_keys_when_the_provider_reports_no_caching(logger: DataDogLLMObsLogger) -> None:
    """An uncached request must not gain zero-valued cache metrics that dilute cache dashboards."""
    payload = build(logger, usage_object={"prompt_tokens_details": None})

    assert "cache_read_input_tokens" not in payload["metrics"]
    assert "cache_write_input_tokens" not in payload["metrics"]
    assert "non_cached_input_tokens" not in payload["metrics"]


def test_reasoning_tokens_are_reported_as_span_metrics(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, usage_object={"completion_tokens_details": {"reasoning_tokens": 128}})

    assert payload["metrics"]["reasoning_output_tokens"] == 128.0


def test_responses_reasoning_tokens_are_reported_as_span_metrics(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, usage_object={"output_tokens_details": {"reasoning_tokens": 64}})

    assert payload["metrics"]["reasoning_output_tokens"] == 64.0


def test_zero_reasoning_tokens_are_not_reported(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, usage_object={"completion_tokens_details": {"reasoning_tokens": 0}})

    assert "reasoning_output_tokens" not in payload["metrics"]


def test_reasoning_tokens_come_from_the_spelling_that_reports_them(logger: DataDogLLMObsLogger) -> None:
    """A chat-details mapping without the count must not shadow the responses spelling that has it."""
    payload = build(
        logger,
        usage_object={
            "completion_tokens_details": {"accepted_prediction_tokens": 5},
            "output_tokens_details": {"reasoning_tokens": 64},
        },
    )

    assert payload["metrics"]["reasoning_output_tokens"] == 64.0


def test_boolean_reasoning_tokens_are_not_a_count(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, usage_object={"completion_tokens_details": {"reasoning_tokens": True}})

    assert "reasoning_output_tokens" not in payload["metrics"]


def test_tool_definitions_are_sent_on_meta(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, model_parameters={"tools": [TOOL_DEFINITION]})

    assert payload["meta"]["tool_definitions"] == [
        {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }
    ]


def test_cost_tags_include_present_categories_and_dimensions(logger: DataDogLLMObsLogger) -> None:
    payload = build(
        logger,
        metadata={
            "user_api_key_user_id": "User 42",
            "user_api_key_alias": "Primary Key",
            "team_alias": "Platform",
            "routing_decision": {
                "tier": "premium",
                "cause": "high_complexity",
                "score": 0.91,
                "escalated": True,
                "signals": ["long prompt"],
                "routed_model": "openai/gpt-5",
            },
        },
        model_group="premium-models",
    )

    assert payload["tags"][-8:] == [
        "team:platform",
        "user:user_42",
        "key_alias:primary_key",
        "model_group:premium-models",
        "router_tier:premium",
        "router_cause:high_complexity",
        "router_escalated:true",
        "routed_model:openai/gpt-5",
    ]
    assert payload["meta"]["metadata"]["_dd"]["cost_tags"] == [
        "team",
        "user",
        "key_alias",
        "model_group",
        "router_tier",
        "router_cause",
        "router_escalated",
        "routed_model",
    ]


def test_missing_cost_tag_values_are_not_declared(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, metadata={"team_alias": "Platform"})

    assert payload["meta"]["metadata"]["_dd"]["cost_tags"] == ["team"]
    assert not any(tag.startswith(("user:", "key_alias:", "model_group:")) for tag in payload["tags"])


def test_values_that_normalize_to_empty_are_not_tagged_or_declared(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, metadata={"user_api_key_user_id": "___", "user_api_key_alias": "!!!"}, model_group="tier-1")

    assert not any(tag in ("user:", "key_alias:") for tag in payload["tags"])
    assert payload["meta"]["metadata"]["_dd"]["cost_tags"] == ["model_group"]


def test_a_valueless_tag_from_the_shared_builder_is_not_declared(logger: DataDogLLMObsLogger) -> None:
    """The team tag comes from the shared builder, which emits it bare when the alias normalizes away."""
    payload = build(logger, metadata={"team_alias": "!!!"}, model_group="tier-1")

    assert "team:" in payload["tags"]
    assert payload["meta"]["metadata"]["_dd"]["cost_tags"] == ["model_group"]


def test_router_fields_are_flattened(logger: DataDogLLMObsLogger) -> None:
    payload = build(
        logger,
        metadata={
            "routing_decision": {
                "tier": "premium",
                "cause": "high_complexity",
                "score": 0.91,
                "escalated": True,
                "signals": ["secret prompt text"],
                "routed_model": "openai/gpt-5",
            }
        },
        model_group="premium-models",
    )

    assert payload["meta"]["metadata"]["router_tier"] == "premium"
    assert payload["meta"]["metadata"]["router_cause"] == "high_complexity"
    assert payload["meta"]["metadata"]["router_score"] == 0.91
    assert payload["meta"]["metadata"]["router_escalated"] is True
    assert payload["meta"]["metadata"]["router_signals"] == ["secret prompt text"]
    assert payload["meta"]["metadata"]["routed_model"] == "openai/gpt-5"


def test_a_context_escalated_route_reports_as_escalated(logger: DataDogLLMObsLogger) -> None:
    """The router records a size-driven escalation under its own key, and it is still an escalation."""
    payload = build(logger, metadata={"routing_decision": {"tier": "premium", "context_escalated": True}})

    assert payload["meta"]["metadata"]["router_escalated"] is True
    assert "router_escalated:true" in payload["tags"]


def test_a_routed_request_that_did_not_escalate_reports_false(logger: DataDogLLMObsLogger) -> None:
    """Without this the escalation dimension is absent on ordinary traffic, so nothing can group by it."""
    payload = build(logger, metadata={"routing_decision": {"tier": "simple", "cause": "heuristic_scorer"}})

    assert payload["meta"]["metadata"]["router_escalated"] is False
    assert "router_escalated:false" in payload["tags"]
    assert "router_escalated" in payload["meta"]["metadata"]["_dd"]["cost_tags"]


def test_a_request_that_never_reached_a_router_has_no_router_fields(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, model_group="premium-models")

    assert "router_escalated" not in payload["meta"]["metadata"]
    assert not any(tag.startswith("router_") for tag in payload["tags"])


def test_redacted_payload_keeps_metrics_and_removes_sensitive_fields(logger: DataDogLLMObsLogger) -> None:
    payload = build_payload(
        messages=[{"role": "user", "content": "secret prompt"}],
        response_message={"role": "assistant", "content": "secret response"},
        usage_object={"prompt_tokens_details": {"cached_tokens": 128}},
        metadata={"routing_decision": {"tier": "premium", "signals": ["secret prompt text"]}},
        model_parameters={"tools": [TOOL_DEFINITION]},
    )
    with patch.dict(os.environ, {"DD_API_KEY": "k", "DD_SITE": "us5.datadoghq.com"}, clear=True):
        with patch("asyncio.create_task"):
            redacted_logger = DataDogLLMObsLogger(turn_off_message_logging=True)
    redacted_payload = redacted_logger.redact_standard_logging_payload_from_model_call_details(payload)
    result = json.loads(
        safe_dumps(
            redacted_logger.create_llm_obs_payload(
                redacted_payload, datetime(2026, 9, 1, 12, 0, 0), datetime(2026, 9, 1, 12, 0, 2)
            )
        )
    )

    assert result["meta"]["input"]["messages"][0]["content"] == "redacted-by-litellm"
    assert result["meta"]["output"]["messages"][0]["content"] == "redacted-by-litellm"
    assert result["meta"]["metadata"]["router_tier"] == "premium"
    assert "router_signals" not in result["meta"]["metadata"]
    assert "routing_decision" not in result["meta"]["metadata"]
    assert "tool_definitions" not in result["meta"]
    assert result["metrics"]["cache_read_input_tokens"] == 128.0
    assert result["metrics"]["total_cost"] == 0.02


SYSTEM_ONE_ANSWERS: Final[dict[str, Any]] = {
    "defect": {"type": "noul", "noul": 0.93},
    "severity": {"type": "choice", "choice": "high", "confidence": 0.8, "probabilities": {"low": 0.2, "high": 0.8}},
    "urgency": {"type": "score", "score": 0.0, "confidence": 0.0, "legend": {}, "probabilities": {}},
}
OPENAI_ANSWERS: Final[tuple[dict[str, Any], ...]] = (
    {"type": "predicate", "name": "defect", "probability": 0.93},
    {"type": "choice", "name": "severity", "choice": "high", "confidence": 0.8, "probabilities": ()},
    {"type": "score", "name": "urgency", "score": 1.0, "confidence": 0.7, "probabilities": ()},
    {"type": "box", "name": "mug", "box": None, "confidence": None},
)


def _choice(name: str | None, confidence: float) -> dict[str, Any]:
    return {"type": "choice", "name": name, "choice": "high", "confidence": confidence, "probabilities": ()}


def _decision_payload(call_type: str, answers: object) -> dict[str, Any]:
    payload = build_payload()
    payload["standard_logging_object"]["call_type"] = call_type
    payload["standard_logging_object"]["response"] = {"model": "jev-latest", "answers": answers}
    return payload


@pytest.mark.parametrize("call_type", ("decisions", "adecisions", "systemone", "asystemone"))
@pytest.mark.parametrize(
    ("answers", "confidence"),
    (
        (SYSTEM_ONE_ANSWERS, {"severity": 0.8, "urgency": 0.0}),
        (OPENAI_ANSWERS, {"severity": 0.8, "urgency": 0.7}),
        ((_choice("1", 0.9), _choice(None, 0.4)), {"0": 0.9, "1": 0.4}),
        ((_choice("severity", 0.9), _choice("severity", 0.4)), {"0": 0.9, "1": 0.4}),
        ((_choice("", 0.9), _choice("severity", 0.4)), {"": 0.9, "severity": 0.4}),
    ),
    ids=("system-one", "openai", "unnamed-question", "repeated-name", "empty-name"),
)
def test_decision_answers_and_confidence_reach_the_span(
    logger: DataDogLLMObsLogger, call_type: str, answers: object, confidence: dict[str, float]
) -> None:
    meta = _span_json(logger, _decision_payload(call_type, answers))["meta"]

    (message,) = meta["output"]["messages"]
    assert message["role"] == "assistant"
    assert json.loads(message["content"]) == json.loads(json.dumps(answers))
    assert meta["metadata"]["decision_confidence"] == confidence


def test_a_non_finite_confidence_never_reaches_the_batch(logger: DataDogLLMObsLogger) -> None:
    answers = (_choice("severity", float("nan")), _choice("urgency", 0.4))
    meta = _span_json(logger, _decision_payload("adecisions", answers))["meta"]

    assert meta["metadata"]["decision_confidence"] == {"urgency": 0.4}


def test_a_redacted_decision_span_keeps_answers_and_confidence_out() -> None:
    meta = _span_json(
        _redacting_logger(turn_off_message_logging=True), _decision_payload("asystemone", SYSTEM_ONE_ANSWERS)
    )["meta"]

    assert meta["output"]["messages"] == [{"role": "assistant", "content": "redacted-by-litellm"}]
    assert "decision_confidence" not in meta["metadata"]
    assert "severity" not in json.dumps(meta)


@pytest.mark.parametrize(
    "response", (None, {}, {"answers": {}}, {"text": "redacted-by-litellm"}, "redacted-by-litellm")
)
def test_a_decision_without_answers_ships_a_span_with_no_output(logger: DataDogLLMObsLogger, response: object) -> None:
    payload = _decision_payload("asystemone", {})
    payload["standard_logging_object"]["response"] = response
    meta = _span_json(logger, payload)["meta"]

    assert meta["output"]["messages"] == []
    assert "decision_confidence" not in meta["metadata"]


def test_answers_on_another_call_type_are_left_alone(logger: DataDogLLMObsLogger) -> None:
    meta = _span_json(logger, _decision_payload("aextraction", SYSTEM_ONE_ANSWERS))["meta"]

    assert meta["output"]["messages"] == []
    assert "decision_confidence" not in meta["metadata"]


def test_redaction_drops_the_routing_record_carried_in_metadata(logger: DataDogLLMObsLogger) -> None:
    """The whole routing record rides along in metadata, so dropping the flat copy alone leaks the prompt."""
    with patch.dict(os.environ, {"DD_API_KEY": "k", "DD_SITE": "us5.datadoghq.com"}, clear=True):
        with patch("asyncio.create_task"):
            redacted_logger = DataDogLLMObsLogger(turn_off_message_logging=True)
    result = json.loads(
        safe_dumps(
            redacted_logger.create_llm_obs_payload(
                build_payload(
                    metadata={
                        "routing_decision": {
                            "tier": "premium",
                            "cause": "keyword_rule",
                            "signals": ["secret prompt text"],
                            "matched_keyword": "secret keyword",
                            "escalation_keyword": "secret escalation",
                        }
                    }
                ),
                datetime(2026, 9, 1, 12, 0, 0),
                datetime(2026, 9, 1, 12, 0, 2),
            )
        )
    )

    assert "routing_decision" not in result["meta"]["metadata"]
    assert result["meta"]["metadata"]["router_tier"] == "premium"
    assert result["meta"]["metadata"]["router_cause"] == "keyword_rule"
    assert "secret" not in safe_dumps(result["meta"]["metadata"])


def test_a_failure_span_redacts_its_messages(logger: DataDogLLMObsLogger) -> None:
    """The redaction hook only runs on success, so the failure span has to redact for itself."""
    failed = build_payload(messages=[{"role": "user", "content": "secret prompt"}])
    failed["standard_logging_object"]["status"] = "failure"
    failed["standard_logging_object"]["response"] = None
    failed["standard_logging_object"]["error_information"] = {"error_message": "boom", "error_class": "BadRequestError"}
    with patch.dict(os.environ, {"DD_API_KEY": "k", "DD_SITE": "us5.datadoghq.com"}, clear=True):
        with patch("asyncio.create_task"):
            redacted_logger = DataDogLLMObsLogger(turn_off_message_logging=True)
    result = json.loads(
        safe_dumps(
            redacted_logger.create_llm_obs_payload(
                failed, datetime(2026, 9, 1, 12, 0, 0), datetime(2026, 9, 1, 12, 0, 2)
            )
        )
    )

    assert result["meta"]["input"]["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert result["meta"]["output"]["messages"] == []
    assert result["status"] == "error"


def test_excluding_messages_from_the_logging_payload_still_ships_the_span(logger: DataDogLLMObsLogger) -> None:
    """`standard_logging_payload_excluded_fields` deletes the key, and a span with no prompt is still a span."""
    payload = build_payload()
    del payload["standard_logging_object"]["messages"]

    span = json.loads(
        safe_dumps(
            logger.create_llm_obs_payload(payload, datetime(2026, 9, 1, 12, 0, 0), datetime(2026, 9, 1, 12, 0, 2))
        )
    )

    assert span["meta"]["input"]["messages"] == []
    assert span["metrics"]["total_cost"] == 0.02


def test_an_explicit_redaction_setting_survives_the_global_params(logger: DataDogLLMObsLogger) -> None:
    """Global params carry defaults for keys the operator never set, and those must not win."""
    with patch.dict(os.environ, {"DD_API_KEY": "k", "DD_SITE": "us5.datadoghq.com"}, clear=True):
        with patch("asyncio.create_task"):
            with patch.object(  # test-quality-ok: the ctor reads this module global with no injection seam
                litellm, "datadog_llm_observability_params", {}
            ):
                configured_logger = DataDogLLMObsLogger(
                    turn_off_message_logging=True
                )  # test-quality-ok: verifies ctor setting

    assert configured_logger.turn_off_message_logging is True


def _redacting_logger(
    **kwargs: Any,
) -> DataDogLLMObsLogger:  # test-quality-ok: shared test factory accepts init variants
    with patch.dict(os.environ, {"DD_API_KEY": "k", "DD_SITE": "us5.datadoghq.com"}, clear=True):
        with patch("asyncio.create_task"):
            return DataDogLLMObsLogger(**kwargs)


def _span_json(logger_under_test: DataDogLLMObsLogger, payload: dict[str, Any]) -> dict[str, Any]:
    span = logger_under_test.create_llm_obs_payload(
        payload, datetime(2026, 9, 1, 12, 0, 0), datetime(2026, 9, 1, 12, 0, 2)
    )
    return json.loads(safe_dumps(span))


SECRET_TOOL_RESULT: Final = '{"city": "Paris", "temp_c": 18, "account_secret": "SECRET-7545"}'
TOOL_CONVERSATION: Final[list[dict[str, Any]]] = [
    {"role": "user", "content": "secret prompt"},
    {"role": "assistant", "content": None, "tool_calls": [ASSISTANT_TOOL_CALL]},
    {"role": "tool", "tool_call_id": "call_abc123", "content": SECRET_TOOL_RESULT},
]


def _redacted_span_as_the_proxy_builds_it(payload: dict[str, Any]) -> dict[str, Any]:
    logger_under_test = _redacting_logger(turn_off_message_logging=True)
    return _span_json(
        logger_under_test, logger_under_test.redact_standard_logging_payload_from_model_call_details(payload)
    )


def test_redaction_keeps_the_conversation_shape_without_its_content() -> None:
    result = _redacted_span_as_the_proxy_builds_it(
        build_payload(
            messages=TOOL_CONVERSATION,
            response_message={"role": "assistant", "content": "secret response", "tool_calls": [ASSISTANT_TOOL_CALL]},
        )
    )

    redacted_call = {
        "name": "get_weather",
        "arguments": "redacted-by-litellm",
        "tool_id": "call_abc123",
        "type": "function",
    }
    assert result["meta"]["input"]["messages"] == [
        {"role": "user", "content": "redacted-by-litellm"},
        {"role": "assistant", "content": "redacted-by-litellm", "tool_calls": [redacted_call]},
        {
            "role": "tool",
            "content": "redacted-by-litellm",
            "tool_results": [
                {"name": "get_weather", "result": "redacted-by-litellm", "tool_id": "call_abc123", "type": "function"}
            ],
        },
    ]
    assert result["meta"]["output"]["messages"] == [
        {"role": "assistant", "content": "redacted-by-litellm", "tool_calls": [redacted_call]}
    ]
    serialized = safe_dumps(result)
    assert "SECRET-7545" not in serialized
    assert "Paris" not in serialized
    assert "secret" not in serialized


def test_redaction_counts_tool_result_tokens_before_replacing_them() -> None:
    payload = build_payload(messages=TOOL_CONVERSATION)
    payload["standard_logging_object"]["model"] = "claude-sonnet-5"

    result = _redacted_span_as_the_proxy_builds_it(payload)

    expected_tokens = litellm.token_counter(model="claude-sonnet-5", text=SECRET_TOOL_RESULT)
    assert expected_tokens > 0
    assert result["metrics"]["tool_output_tokens"] == float(expected_tokens)
    assert result["metrics"]["input_tokens"] == 4447.0


def test_tool_output_tokens_sum_every_result_in_the_request(logger: DataDogLLMObsLogger) -> None:
    payload = build(
        logger,
        messages=[
            {"role": "tool", "tool_call_id": "call_1", "content": "one two three"},
            {"role": "tool", "tool_call_id": "call_2", "content": "four five six seven"},
        ],
    )

    assert payload["metrics"]["tool_output_tokens"] == float(
        litellm.token_counter(text="one two three") + litellm.token_counter(text="four five six seven")
    )


def test_a_request_without_tool_results_reports_no_tool_output_tokens(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, messages=[{"role": "user", "content": "hi"}])

    assert "tool_output_tokens" not in payload["metrics"]
    assert "tool_output_tokens" not in _redacted_span_as_the_proxy_builds_it(build_payload())["metrics"]


def test_a_tool_that_returned_nothing_still_counts_as_zero_tool_output_tokens(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, messages=[{"role": "tool", "tool_call_id": "call_1", "content": ""}])

    assert payload["metrics"]["tool_output_tokens"] == 0.0


def test_redaction_keeps_anthropic_tool_blocks_as_structure_only() -> None:
    result = _redacted_span_as_the_proxy_builds_it(
        build_payload(
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": SECRET_TOOL_RESULT}],
                },
            ]
        )
    )

    assert result["meta"]["input"]["messages"] == [
        {
            "role": "assistant",
            "content": "redacted-by-litellm",
            "tool_calls": [
                {"name": "get_weather", "arguments": "redacted-by-litellm", "tool_id": "toolu_1", "type": "tool_use"}
            ],
        },
        {
            "role": "user",
            "content": "redacted-by-litellm",
            "tool_results": [
                {"name": "get_weather", "result": "redacted-by-litellm", "tool_id": "toolu_1", "type": "function"}
            ],
        },
    ]
    assert "Paris" not in safe_dumps(result)


def test_redaction_blanks_tool_identifiers_that_are_not_strings() -> None:
    result = _redacted_span_as_the_proxy_builds_it(
        build_payload(
            messages=[
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": {"leak": "SECRET-7545"}, "type": ["SECRET-7545"], "function": {"name": ["SECRET-7545"]}}
                    ],
                }
            ]
        )
    )

    assert result["meta"]["input"]["messages"][0]["tool_calls"] == [
        {"name": "", "arguments": "redacted-by-litellm", "tool_id": "", "type": ""}
    ]
    assert "SECRET-7545" not in safe_dumps(result)


def test_the_shared_hook_still_strips_what_redaction_governs_besides_messages() -> None:
    payload = build_payload(messages=TOOL_CONVERSATION)
    payload["standard_logging_object"]["classifier_input"] = {"system": "SECRET-7545"}
    logger_under_test = _redacting_logger(turn_off_message_logging=True)

    with patch.object(  # test-quality-ok: the hook reads this module global with no injection seam
        litellm, "standard_logging_payload_excluded_fields", ["response"]
    ):
        redacted = logger_under_test.redact_standard_logging_payload_from_model_call_details(payload)

    assert "classifier_input" not in redacted["standard_logging_object"]
    assert "response" not in redacted["standard_logging_object"]
    assert redacted["standard_logging_object"]["messages"] == TOOL_CONVERSATION
    assert payload["standard_logging_object"]["classifier_input"] == {"system": "SECRET-7545"}


def test_redaction_drops_unrecognized_and_malformed_message_roles() -> None:
    """Caller-controlled role values must not bypass redaction or crash span creation."""
    result = _span_json(
        _redacting_logger(turn_off_message_logging=True),
        build_payload(
            messages=[
                {"role": "SECRET-39402", "content": "hello"},
                {"role": ["SECRET-39402"], "content": "hello"},
                {"role": {"secret": "SECRET-39402"}, "content": "hello"},
                {"role": "agent", "content": "hello"},
            ]
        ),
    )

    assert result["meta"]["input"]["messages"] == [
        {"role": "", "content": "redacted-by-litellm"},
        {"role": "", "content": "redacted-by-litellm"},
        {"role": "", "content": "redacted-by-litellm"},
        {"role": "agent", "content": "redacted-by-litellm"},
    ]
    assert "SECRET-39402" not in safe_dumps(result)


def test_the_deprecated_message_logging_flag_engages_the_same_redaction() -> None:
    """The platform redacts for `message_logging is not True`, so this callback's own gate must agree."""
    result = _span_json(
        _redacting_logger(message_logging=False),
        build_payload(
            messages=[{"role": "user", "content": "secret prompt"}],
            model_parameters={"tools": [TOOL_DEFINITION]},
            metadata={"routing_decision": {"tier": "premium", "signals": ["secret prompt text"]}},
        ),
    )

    assert result["meta"]["input"]["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert "tool_definitions" not in result["meta"]
    assert "routing_decision" not in result["meta"]["metadata"]


def test_a_truthy_redaction_setting_redacts_like_the_shared_hook() -> None:
    """The shared hook redacts on truthiness, so a config-provided string must not half-redact the span."""
    result = _span_json(
        _redacting_logger(turn_off_message_logging="yes"),
        build_payload(messages=[{"role": "user", "content": "secret prompt"}]),
    )

    assert result["meta"]["input"]["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]


def test_redaction_drops_every_prompt_carrying_metadata_record(logger: DataDogLLMObsLogger) -> None:
    """Tool arguments, retrieved text, and the guardrail's copy of the request ride in metadata records too."""
    sensitive_metadata: dict[str, Any] = {
        "requester_metadata": {"note": "secret prompt text"},
        "prompt_management_metadata": {"prompt_id": "p1", "prompt_variables": {"topic": "secret"}},
        "mcp_tool_call_metadata": {"name": "search", "arguments": {"query": "secret"}},
        "vector_store_request_metadata": [{"query": "secret"}],
    }

    def sensitive_payload() -> dict[str, Any]:
        payload = build_payload(metadata=sensitive_metadata)
        payload["standard_logging_object"]["guardrail_information"] = [
            {"guardrail_name": "g", "guardrail_request": {"messages": [{"content": "secret prompt"}]}}
        ]
        return payload

    redacted = _span_json(_redacting_logger(turn_off_message_logging=True), sensitive_payload())
    unredacted = _span_json(logger, sensitive_payload())

    assert "secret" not in safe_dumps(redacted["meta"]["metadata"])
    for record in sensitive_metadata:
        assert record not in redacted["meta"]["metadata"]
        assert record in unredacted["meta"]["metadata"]
    assert redacted["meta"]["metadata"]["guardrail_information"] == [
        {"guardrail_name": "g", "guardrail_request": "REDACTED_BY_LITELM"}
    ]  # the record survives; only the field quoting the prompt is replaced
    assert unredacted["meta"]["metadata"]["guardrail_information"] is not None


_AUDIT_RECORD: Final[StandardLoggingGuardrailInformation] = StandardLoggingGuardrailInformation(
    guardrail_name="bedrock-pii",
    guardrail_provider="bedrock",
    guardrail_mode=GuardrailEventHooks.pre_call,
    guardrail_status="guardrail_intervened",
    guardrail_response={"action": "MASK", "match": "alice@acme.com"},
    match_details=[{"pattern": "email", "match": "alice@acme.com"}],
    classification="the user asked for alice@acme.com",
    masked_entity_count={"EMAIL": 2},
    violation_categories=["pii"],
    duration=0.01,
)


def _payload_with_guardrail_record(guardrail_information: object) -> dict[str, Any]:
    payload = build_payload()
    payload["standard_logging_object"]["guardrail_information"] = guardrail_information
    return payload


def test_redaction_keeps_the_guardrail_audit_record(logger: DataDogLLMObsLogger) -> None:
    """Redaction removes the prompt, not the operator's record that a guardrail intervened."""
    redacted = _span_json(
        _redacting_logger(turn_off_message_logging=True),
        _payload_with_guardrail_record([dict(_AUDIT_RECORD)]),
    )
    record = redacted["meta"]["metadata"]["guardrail_information"][0]

    for field in ("guardrail_request", "guardrail_response", "match_details", "classification"):
        assert record.get(field, "REDACTED_BY_LITELM") == "REDACTED_BY_LITELM"
    assert record["guardrail_name"] == "bedrock-pii"
    assert record["guardrail_provider"] == "bedrock"
    assert record["guardrail_mode"] == "pre_call"
    assert record["guardrail_status"] == "guardrail_intervened"
    assert record["masked_entity_count"] == {"EMAIL": 2}
    assert record["violation_categories"] == ["pii"]
    assert record["duration"] == 0.01
    assert "alice@acme.com" not in safe_dumps(redacted["meta"]["metadata"])


def test_a_caller_supplied_redaction_header_cannot_blank_the_guardrail_record(
    logger: DataDogLLMObsLogger,
) -> None:
    """Any key may redact its own prompts with the header; none may erase what a guardrail caught."""
    payload = _payload_with_guardrail_record([dict(_AUDIT_RECORD)])
    payload["litellm_params"] = {"metadata": {"headers": {"x-litellm-enable-message-redaction": "true"}}}

    span = _span_json(logger, payload)
    record = span["meta"]["metadata"]["guardrail_information"][0]

    assert span["meta"]["input"]["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert record["guardrail_status"] == "guardrail_intervened"
    assert record["masked_entity_count"] == {"EMAIL": 2}
    assert "alice@acme.com" not in safe_dumps(span["meta"]["metadata"])


def test_a_guardrails_own_extra_field_never_reaches_a_redacted_span(logger: DataDogLLMObsLogger) -> None:
    """A guardrail may record whatever it likes; only classified fields survive redaction."""
    span = _span_json(
        _redacting_logger(turn_off_message_logging=True),
        _payload_with_guardrail_record([{**_AUDIT_RECORD, "matched_text": "the caller asked about alice@acme.com"}]),
    )
    record = span["meta"]["metadata"]["guardrail_information"][0]

    assert "matched_text" not in record
    assert record["guardrail_status"] == "guardrail_intervened"
    assert "alice@acme.com" not in safe_dumps(span["meta"]["metadata"])


def test_a_lone_guardrail_record_survives_redaction(logger: DataDogLLMObsLogger) -> None:
    """A guardrail that writes the metadata key itself leaves one record, not a list of them."""
    span = _span_json(
        _redacting_logger(turn_off_message_logging=True),
        _payload_with_guardrail_record(dict(_AUDIT_RECORD)),
    )
    metadata = span["meta"]["metadata"]

    assert metadata["guardrail_information"] == [
        {
            "guardrail_name": "bedrock-pii",
            "guardrail_provider": "bedrock",
            "guardrail_mode": "pre_call",
            "guardrail_status": "guardrail_intervened",
            "guardrail_response": "REDACTED_BY_LITELM",
            "match_details": "REDACTED_BY_LITELM",
            "classification": "REDACTED_BY_LITELM",
            "masked_entity_count": {"EMAIL": 2},
            "violation_categories": ["pii"],
            "duration": 0.01,
        }
    ]
    assert metadata["latency_metrics"]["guardrail_overhead_time_ms"] == 10.0


@pytest.mark.parametrize("guardrail_information", [None, [], 5, "abc", [None, "x"], {}])
def test_odd_guardrail_shapes_still_produce_a_span(
    guardrail_information: object,
) -> None:
    """The redacted branch replaced an expression that could not fail, so it must not start failing."""
    span = _span_json(
        _redacting_logger(turn_off_message_logging=True),
        _payload_with_guardrail_record(guardrail_information),
    )

    assert span["meta"]["input"]["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert span["meta"]["metadata"]["guardrail_information"] in (None, [], [{}])


def test_a_redacted_span_carries_every_declared_guardrail_field() -> None:
    """A field added to the record without a redaction decision would be dropped, so it fails here."""
    declared = dict.fromkeys(StandardLoggingGuardrailInformation.__annotations__, "alice@acme.com")
    payload = _payload_with_guardrail_record([{**declared, "duration": 0.01}])

    span = _span_json(_redacting_logger(turn_off_message_logging=True), payload)
    record = span["meta"]["metadata"]["guardrail_information"][0]

    assert set(record) == set(declared)
    for field in ("guardrail_request", "guardrail_response", "match_details", "classification"):
        assert record[field] == "REDACTED_BY_LITELM"


def test_tool_definitions_accept_the_bare_anthropic_shape(logger: DataDogLLMObsLogger) -> None:
    """The Anthropic surface declares tools unwrapped, with input_schema instead of parameters."""
    payload = build(
        logger,
        model_parameters={"tools": [{"name": "get_weather", "description": "d", "input_schema": {"type": "object"}}]},
    )

    assert payload["meta"]["tool_definitions"] == [
        {"name": "get_weather", "description": "d", "schema": {"type": "object"}}
    ]


def test_meta_omits_tool_definitions_when_no_tools_were_offered(logger: DataDogLLMObsLogger) -> None:
    assert "tool_definitions" not in build(logger)["meta"]


def test_a_ddtrace_integer_parent_id_is_forwarded_as_its_string(logger: DataDogLLMObsLogger) -> None:
    """ddtrace hands span ids as ints; dropping them detaches the span from its APM trace."""
    kwargs = build_payload()
    kwargs["litellm_params"]["metadata"]["parent_id"] = 8675309
    start = datetime(2026, 9, 1, 12, 0, 0)
    span = json.loads(safe_dumps(logger.create_llm_obs_payload(kwargs, start, start + timedelta(seconds=2))))
    assert span["parent_id"] == "8675309"


def test_unparseable_tool_arguments_are_preserved_rather_than_dropped(logger: DataDogLLMObsLogger) -> None:
    """A truncated argument string is still the only record of what the model tried to call."""
    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"city":'}}],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"][0]["arguments"] == '{"city":'


def test_oversized_tool_arguments_ship_unparsed(logger: DataDogLLMObsLogger) -> None:
    """
    Decoding attacker-sized compact JSON multiplies memory for a span that is only logging.

    This payload is perfectly valid JSON, so the only reason it arrives as a string is the
    size bound; a smaller copy of the same shape comes back as an object below.
    """
    oversized = '{"a":"' + "x" * 300_000 + '"}'

    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": oversized}}],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"][0]["arguments"] == oversized


def test_valid_arguments_below_the_bound_still_parse(logger: DataDogLLMObsLogger) -> None:
    """The size bound must not swallow ordinary arguments; this is the oversized test's control."""
    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a":"' + "x" * 64 + '"}'}}
            ],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"][0]["arguments"] == {"a": "x" * 64}


def test_a_result_is_named_even_when_its_call_had_unparseable_arguments(logger: DataDogLLMObsLogger) -> None:
    """Correlating a result to its call reads ids and names, so bad arguments cannot break linking."""
    payload = build(
        logger,
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_abc123", "type": "function", "function": {"name": "get_weather", "arguments": "{"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_abc123", "content": "18C"},
        ],
    )

    assert payload["meta"]["input"]["messages"][1]["tool_results"] == [
        {"name": "get_weather", "result": "18C", "tool_id": "call_abc123", "type": "function"}
    ]


def test_deeply_nested_tool_arguments_do_not_drop_the_span(logger: DataDogLLMObsLogger) -> None:
    """json.loads raises RecursionError, not JSONDecodeError, on hostile nesting."""
    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "[" * 50_000}}],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"][0]["arguments"] == "[" * 50_000


def test_tool_arguments_that_parse_to_a_non_object_stay_a_string(logger: DataDogLLMObsLogger) -> None:
    """Datadog types arguments as an object, so a bare JSON scalar must not land there as one."""
    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "42"}}],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"][0]["arguments"] == "42"


def test_a_tool_without_a_name_is_not_offered_as_a_definition(logger: DataDogLLMObsLogger) -> None:
    """A nameless tool cannot be matched to a call, so it is dropped rather than sent blank."""
    payload = build(logger, model_parameters={"tools": [{"function": {"description": "no name"}}, TOOL_DEFINITION]})

    assert [tool["name"] for tool in payload["meta"]["tool_definitions"]] == ["get_weather"]


def test_a_tool_definition_without_a_schema_omits_the_field(logger: DataDogLLMObsLogger) -> None:
    """An empty schema object would read as a tool that takes no arguments, which is a different claim."""
    payload = build(logger, model_parameters={"tools": [{"name": "ping", "description": "d"}]})

    assert payload["meta"]["tool_definitions"] == [{"name": "ping", "description": "d"}]


def test_a_non_dict_message_still_reaches_datadog(logger: DataDogLLMObsLogger) -> None:
    """Callers can log arbitrary message payloads, and dropping the span over one loses the request."""
    payload = build(logger, messages=["just a bare string"])

    assert payload["meta"]["input"]["messages"] == [{"input": "just a bare string"}]


def test_messages_logged_as_a_bare_string_still_reach_datadog(logger: DataDogLLMObsLogger) -> None:
    payload = build(logger, messages="the whole prompt as one string")

    assert payload["meta"]["input"]["messages"] == [{"input": "the whole prompt as one string"}]


def test_non_chat_call_types_log_an_empty_input(logger: DataDogLLMObsLogger) -> None:
    """Embedding and image calls carry no messages; fabricating an "None" turn misreads in Datadog."""
    payload = build(logger, messages=None)

    assert payload["meta"]["input"]["messages"] == []


def test_anthropic_tool_blocks_map_to_tool_calls_and_results(logger: DataDogLLMObsLogger) -> None:
    """/v1/messages carries tool traffic as content blocks, not OpenAI fields."""
    payload = build(
        logger,
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Weather in Tokyo?"}]},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}]},
        ],
    )

    assistant, result_turn = payload["meta"]["input"]["messages"][1:3]
    assert assistant["tool_calls"] == [
        {"name": "get_weather", "arguments": {"city": "Tokyo"}, "tool_id": "toolu_1", "type": "tool_use"}
    ]
    assert result_turn["tool_results"] == [
        {"name": "get_weather", "result": "18C", "tool_id": "toolu_1", "type": "function"}
    ]


def test_content_with_no_text_parts_is_preserved_not_blanked(logger: DataDogLLMObsLogger) -> None:
    """A content list the mapper does not understand must ride along, not be erased."""
    blocks = [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
    payload = build(logger, messages=[{"role": "user", "content": blocks}])

    assert payload["meta"]["input"]["messages"][0]["content"] == blocks


def test_multimodal_content_parts_are_flattened_to_text(logger: DataDogLLMObsLogger) -> None:
    """Datadog types Message.content as a string, so content lists collapse to their text."""
    payload = build(
        logger,
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "describe "}, {"type": "text", "text": "this"}]}
        ],
    )

    assert payload["meta"]["input"]["messages"][0]["content"] == "describe this"


def test_mapping_input_messages_does_not_mutate_the_shared_payload(logger: DataDogLLMObsLogger) -> None:
    """Sibling callbacks read the same messages list, so flattening must not write through it."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    kwargs = build_payload(messages=messages)
    start = datetime(2026, 9, 1, 12, 0, 0)

    logger.create_llm_obs_payload(kwargs, start, start + timedelta(seconds=1))

    assert messages[0]["content"] == [{"type": "text", "text": "hi"}]


def test_reasoning_content_survives_the_mapping(logger: DataDogLLMObsLogger) -> None:
    payload = build(
        logger,
        response_message={"role": "assistant", "content": "answer", "reasoning_content": "thinking"},
    )

    assert payload["meta"]["output"]["messages"][0]["reasoning_content"] == "thinking"


@pytest.mark.parametrize(
    ("raw_arguments", "shipped"),
    [
        ('{"city": "Paris", "days": [1, 2]}', {"city": "Paris", "days": [1, 2]}),
        ("{}", {}),
        ("[1, 2]", "[1, 2]"),
        ("null", "null"),
        ("true", "true"),
        ('"text"', '"text"'),
        ("1.5", "1.5"),
        ("", ""),
    ],
)
def test_tool_arguments_ship_as_an_object_only_when_they_decode_to_one(
    logger: DataDogLLMObsLogger, raw_arguments: str, shipped: object
) -> None:
    payload = build(
        logger,
        response_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": raw_arguments}}],
        },
    )

    assert payload["meta"]["output"]["messages"][0]["tool_calls"][0]["arguments"] == shipped


INTAKE_URL: Final = "https://api.us5.datadoghq.com/api/intake/llm-obs/v1/trace/spans"


@pytest.fixture
def logger_built_without_event_loop(monkeypatch: pytest.MonkeyPatch) -> DataDogLLMObsLogger:
    monkeypatch.setenv("DD_API_KEY", "k")
    monkeypatch.setenv("DD_SITE", "us5.datadoghq.com")
    monkeypatch.delenv("LITELLM_DD_AGENT_HOST", raising=False)
    monkeypatch.delenv("DD_BASE_URL", raising=False)
    return DataDogLLMObsLogger(flush_interval=0.01)


@pytest.fixture
def sync_sends(monkeypatch: pytest.MonkeyPatch) -> Iterator[ThreadPoolExecutor]:
    from litellm.integrations.datadog import datadog_llm_obs

    with ThreadPoolExecutor(max_workers=1) as threads:
        monkeypatch.setattr(datadog_llm_obs, "executor", threads)
        yield threads


@pytest.mark.parametrize(
    ("status", "span_status"),
    [("success", "ok"), ("failure", "error")],
)
def test_sync_sdk_call_sends_its_span_without_an_event_loop(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    status: str,
    span_status: str,
    sync_sends: ThreadPoolExecutor,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    kwargs: Final = build_payload()
    kwargs["standard_logging_object"]["call_type"] = "completion"
    kwargs["standard_logging_object"]["status"] = status
    if status == "failure":
        kwargs["standard_logging_object"]["error_information"] = {
            "error_message": "provider refused the request",
            "error_class": "BadRequestError",
        }
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    log_event: Final = (
        logger_built_without_event_loop.log_success_event
        if status == "success"
        else logger_built_without_event_loop.log_failure_event
    )

    log_event(kwargs, None, start, start + timedelta(seconds=2))
    sync_sends.shutdown(wait=True)

    assert intake.call_count == 1
    spans: Final = json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]
    assert [(span["status"], span["metrics"]["total_tokens"]) for span in spans] == [(span_status, 4954)]


@pytest.mark.parametrize("hook", ["log_success_event", "log_failure_event"])
def test_async_sdk_call_is_not_sent_a_second_time_by_the_sync_hook(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    hook: str,
    sync_sends: ThreadPoolExecutor,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    kwargs: Final = build_payload()
    kwargs["litellm_params"]["acompletion"] = True
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    getattr(logger_built_without_event_loop, hook)(kwargs, None, start, start + timedelta(seconds=2))
    sync_sends.shutdown(wait=True)

    assert intake.call_count == 0


@pytest.mark.asyncio
async def test_logger_built_without_event_loop_still_flushes_async_spans_on_the_interval(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: Final = asyncio.Event()
    interval_elapsed: Final = asyncio.Event()

    async def sleep_until_the_test_ends_the_interval(_: float) -> None:
        await interval_elapsed.wait()
        interval_elapsed.clear()

    monkeypatch.setattr(asyncio, "sleep", sleep_until_the_test_ends_the_interval)

    def accept(_: httpx.Request) -> httpx.Response:
        sent.set()
        return httpx.Response(202)

    intake: Final = respx_mock.post(INTAKE_URL).mock(side_effect=accept)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    await logger_built_without_event_loop.async_log_success_event(
        build_payload(), None, start, start + timedelta(seconds=2)
    )
    assert intake.call_count == 0, "one span is below the batch size, so only the interval may send it"
    interval_elapsed.set()
    await sent.wait()

    assert len(json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]) == 1


class _AppThreadWithItsOwnEventLoop:
    def __init__(self) -> None:
        self._ready: Final = threading.Event()
        self._thread: Final = threading.Thread(target=lambda: asyncio.run(self._serve()))
        self._thread.start()
        assert self._ready.wait(timeout=30)

    async def _serve(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._done = asyncio.Event()
        self._ready.set()
        _ = await self._done.wait()

    def log_one_call(self, logger: DataDogLLMObsLogger) -> None:
        start: Final = datetime(2026, 9, 1, 12, 0, 0)
        asyncio.run_coroutine_threadsafe(
            logger.async_log_success_event(build_payload(), None, start, start + timedelta(seconds=2)), self.loop
        ).result(timeout=30)

    def exit(self) -> None:
        if self._thread.is_alive():
            _ = self.loop.call_soon_threadsafe(self._done.set)
        self._thread.join(timeout=30)


_FlushTimer = tuple[asyncio.AbstractEventLoop, asyncio.Event]
_TaskResult = TypeVar("_TaskResult")
_REAL_SLEEP: Final = asyncio.sleep


@pytest.fixture
def flush_timers(monkeypatch: pytest.MonkeyPatch) -> "queue.Queue[_FlushTimer]":
    armed: Final[queue.Queue[_FlushTimer]] = queue.Queue()

    async def sleep_until_the_test_fires_the_timer(_: float) -> None:
        fired: Final = asyncio.Event()
        armed.put((asyncio.get_running_loop(), fired))
        _ = await fired.wait()

    monkeypatch.setattr(asyncio, "sleep", sleep_until_the_test_fires_the_timer)
    return armed


@pytest.fixture
def spans_reaching_datadog(
    logger_built_without_event_loop: DataDogLLMObsLogger, respx_mock: respx.MockRouter
) -> "queue.Queue[int]":
    batches: Final[queue.Queue[int]] = queue.Queue()

    def accept(request: httpx.Request) -> httpx.Response:
        batches.put(len(json.loads(request.content)["data"]["attributes"]["spans"]))
        return httpx.Response(202)

    _ = respx_mock.post(INTAKE_URL).mock(side_effect=accept)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    return batches


def test_app_logging_from_two_event_loops_in_turn_arms_one_flush_timer_and_sends_every_span(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    flush_timers: "queue.Queue[_FlushTimer]",
    spans_reaching_datadog: "queue.Queue[int]",
) -> None:
    first: Final = _AppThreadWithItsOwnEventLoop()
    second: Final = _AppThreadWithItsOwnEventLoop()
    try:
        for app_thread in (first, second, first, second, first, second):
            app_thread.log_one_call(logger_built_without_event_loop)

        timer_loop, fire = flush_timers.get(timeout=30)
        assert flush_timers.empty(), "each switch between event loops must not arm another flush timer"
        _ = timer_loop.call_soon_threadsafe(fire.set)

        assert spans_reaching_datadog.get(timeout=30) == 6
    finally:
        first.exit()
        second.exit()


def test_spans_queued_from_a_second_event_loop_are_still_sent_after_the_first_loop_exits(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    flush_timers: "queue.Queue[_FlushTimer]",
    spans_reaching_datadog: "queue.Queue[int]",
) -> None:
    first: Final = _AppThreadWithItsOwnEventLoop()
    second: Final = _AppThreadWithItsOwnEventLoop()
    try:
        first.log_one_call(logger_built_without_event_loop)
        second.log_one_call(logger_built_without_event_loop)
        assert flush_timers.get(timeout=30)[0] is first.loop
        first.exit()

        timer_loop, fire = flush_timers.get(timeout=30)
        assert timer_loop is second.loop, "the loop that is still running must take over the flush timer"
        _ = timer_loop.call_soon_threadsafe(fire.set)

        assert spans_reaching_datadog.get(timeout=30) == 2
    finally:
        first.exit()
        second.exit()


class _LoopThatCollectsGarbageWhenRunningCodeCreatesATask(asyncio.SelectorEventLoop):
    def create_task(
        self,
        coro: Coroutine[object, object, _TaskResult],
        *,
        name: str | None = None,
        context: contextvars.Context | None = None,
    ) -> asyncio.Task[_TaskResult]:
        if self.is_running():
            _ = gc.collect()
        if context is None:
            return super().create_task(coro, name=name)
        return super().create_task(coro, name=name, context=context)


def test_sync_calls_that_each_log_on_a_short_lived_event_loop_never_freeze_on_a_discarded_flush_timer(
    logger_built_without_event_loop: DataDogLLMObsLogger,
) -> None:
    logger_built_without_event_loop.flush_interval = 3600
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    logged: Final[list[int]] = []

    async def log_one_call_and_let_its_flush_timer_start() -> None:
        await logger_built_without_event_loop.async_log_success_event(
            build_payload(), None, start, start + timedelta(seconds=2)
        )
        await asyncio.sleep(0)

    def log_each_call_on_its_own_loop() -> None:
        for call in range(4):
            loop = _LoopThatCollectsGarbageWhenRunningCodeCreatesATask()
            loop.run_until_complete(log_one_call_and_let_its_flush_timer_start())
            loop.close()
            logged.append(call)

    app_thread: Final = threading.Thread(target=log_each_call_on_its_own_loop, daemon=True)
    app_thread.start()
    app_thread.join(timeout=30)

    assert logged == [0, 1, 2, 3], f"logging froze after calls {logged} while a discarded flush timer was collected"


def test_event_loop_that_runs_only_during_its_own_calls_still_sends_its_spans_when_another_loop_logs_in_between(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    flush_timers: "queue.Queue[_FlushTimer]",
    respx_mock: respx.MockRouter,
) -> None:
    sent: Final = asyncio.Event()

    def accept(_: httpx.Request) -> httpx.Response:
        sent.set()
        return httpx.Response(202)

    intake: Final = respx_mock.post(INTAKE_URL).mock(side_effect=accept)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    first: Final = asyncio.new_event_loop()
    second: Final = asyncio.new_event_loop()
    try:
        for paused_loop in (first, second, first, second):
            paused_loop.run_until_complete(
                logger_built_without_event_loop.async_log_success_event(
                    build_payload(), None, start, start + timedelta(seconds=2)
                )
            )
        while not flush_timers.empty():
            timer_loop, fire = flush_timers.get()
            if timer_loop is first:
                fire.set()

        first.run_until_complete(asyncio.wait_for(sent.wait(), timeout=30))

        assert len(json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]) == 4
    finally:
        first.close()
        second.close()


def test_paused_event_loop_whose_flush_timer_fires_during_another_loops_send_still_sends_later_spans(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    flush_timers: "queue.Queue[_FlushTimer]",
    respx_mock: respx.MockRouter,
) -> None:
    send_started: Final = asyncio.Event()
    intake_replies: Final = asyncio.Event()
    batch_sizes: Final[list[int]] = []

    async def reply_when_the_test_allows(request: httpx.Request) -> httpx.Response:
        batch_sizes.append(len(json.loads(request.content)["data"]["attributes"]["spans"]))
        send_started.set()
        if len(batch_sizes) == 1:
            _ = await intake_replies.wait()
        return httpx.Response(202)

    _ = respx_mock.post(INTAKE_URL).mock(side_effect=reply_when_the_test_allows)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    def log_one_call_on(paused_loop: asyncio.AbstractEventLoop) -> None:
        paused_loop.run_until_complete(
            logger_built_without_event_loop.async_log_success_event(
                build_payload(), None, start, start + timedelta(seconds=2)
            )
        )

    def fire_the_flush_timer_of(paused_loop: asyncio.AbstractEventLoop) -> None:
        armed: Final = [flush_timers.get() for _ in range(flush_timers.qsize())]
        for timer in armed:
            if timer[0] is paused_loop:
                timer[1].set()
            else:
                flush_timers.put(timer)

    first: Final = asyncio.new_event_loop()
    second: Final = asyncio.new_event_loop()
    third: Final = asyncio.new_event_loop()
    try:
        for paused_loop in (first, second, third):
            log_one_call_on(paused_loop)
        fire_the_flush_timer_of(first)
        first.run_until_complete(asyncio.wait_for(send_started.wait(), timeout=30))
        send_started.clear()

        for paused_loop in (second, third):
            fire_the_flush_timer_of(paused_loop)
            paused_loop.run_until_complete(_REAL_SLEEP(0))
        intake_replies.set()
        first.run_until_complete(_REAL_SLEEP(0))
        log_one_call_on(second)
        fire_the_flush_timer_of(third)
        third.run_until_complete(asyncio.wait_for(send_started.wait(), timeout=30))

        assert batch_sizes == [3, 1], "a loop's timer must outlive the turns it skipped while another loop was sending"
    finally:
        first.close()
        second.close()
        third.close()


def test_sync_sdk_call_gives_up_on_a_stalled_intake_within_seconds(
    logger_built_without_event_loop: DataDogLLMObsLogger, respx_mock: respx.MockRouter, sync_sends: ThreadPoolExecutor
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    logger_built_without_event_loop.log_success_event(build_payload(), None, start, start + timedelta(seconds=2))
    sync_sends.shutdown(wait=True)

    timeouts: Final = intake.calls[0].request.extensions["timeout"]
    assert all(0 < seconds <= 10 for seconds in timeouts.values())


@pytest.mark.parametrize("hook", ["log_success_event", "log_failure_event"])
def test_sync_sdk_call_returns_to_the_caller_before_a_slow_intake_replies(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    sync_sends: ThreadPoolExecutor,
    hook: str,
) -> None:
    caller_resumed: Final = threading.Event()
    caller_resumed_before_reply: Final[list[bool]] = []

    def reply_slowly(_: httpx.Request) -> httpx.Response:
        caller_resumed_before_reply.append(caller_resumed.wait(timeout=5))
        return httpx.Response(202)

    _ = respx_mock.post(INTAKE_URL).mock(side_effect=reply_slowly)
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    getattr(logger_built_without_event_loop, hook)(build_payload(), None, start, start + timedelta(seconds=2))
    caller_resumed.set()
    sync_sends.shutdown(wait=True)

    assert caller_resumed_before_reply == [True]


@pytest.mark.parametrize("hook", ["log_success_event", "log_failure_event"])
def test_sync_sdk_span_is_still_sent_when_the_script_is_already_exiting(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    sync_sends: ThreadPoolExecutor,
    hook: str,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    sync_sends.shutdown(wait=True)

    getattr(logger_built_without_event_loop, hook)(build_payload(), None, start, start + timedelta(seconds=2))

    assert intake.call_count == 1


def test_sync_sdk_span_is_still_sent_when_the_logging_backlog_is_full(
    logger_built_without_event_loop: DataDogLLMObsLogger, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.integrations.datadog import datadog_llm_obs
    from litellm.litellm_core_utils.thread_pool_executor import BoundedLoggingThreadPoolExecutor

    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    release: Final = threading.Event()
    with BoundedLoggingThreadPoolExecutor(max_workers=1, max_pending_tasks=1) as threads:
        monkeypatch.setattr(datadog_llm_obs, "executor", threads)
        _ = threads.submit(release.wait, 5)

        logger_built_without_event_loop.log_success_event(build_payload(), None, start, start + timedelta(seconds=2))
        sent_while_backlog_was_full: Final = intake.call_count
        release.set()

    assert sent_while_backlog_was_full == 1


@pytest.mark.respx(assert_all_called=False)
def test_mock_mode_keeps_sync_sdk_spans_off_the_network(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, sync_sends: ThreadPoolExecutor
) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

    for owner in (HTTPHandler, AsyncHTTPHandler, httpx.Client):
        monkeypatch.setattr(owner, "post", owner.post)
    monkeypatch.setenv("DATADOG_MOCK", "true")
    monkeypatch.setenv("DD_API_KEY", "k")
    monkeypatch.setenv("DD_SITE", "us5.datadoghq.com")
    monkeypatch.delenv("LITELLM_DD_AGENT_HOST", raising=False)
    monkeypatch.delenv("DD_BASE_URL", raising=False)
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    DataDogLLMObsLogger().log_success_event(build_payload(), None, start, start + timedelta(seconds=2))
    sync_sends.shutdown(wait=True)

    assert intake.call_count == 0


@pytest.mark.parametrize("hook", ["log_success_event", "log_failure_event"])
def test_sync_sdk_span_leaves_out_fields_the_operator_excluded(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    hook: str,
    sync_sends: ThreadPoolExecutor,
) -> None:
    monkeypatch.setattr(litellm, "standard_logging_payload_excluded_fields", ["messages"])
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    kwargs: Final = build_payload()
    kwargs["standard_logging_object"]["messages"] = [{"role": "user", "content": "the excluded prompt"}]
    start: Final = datetime(2026, 9, 1, 12, 0, 0)

    getattr(logger_built_without_event_loop, hook)(kwargs, None, start, start + timedelta(seconds=2))
    sync_sends.shutdown(wait=True)

    assert intake.call_count == 1
    assert "the excluded prompt" not in intake.calls[0].request.content.decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure"])
async def test_sync_stream_read_with_async_for_is_sent_once_when_both_hooks_run(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    outcome: str,
    sync_sends: ThreadPoolExecutor,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    kwargs: Final = build_payload()
    kwargs["litellm_call_id"] = "call-read-with-async-for"
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    end: Final = start + timedelta(seconds=2)

    await getattr(logger_built_without_event_loop, f"async_log_{outcome}_event")(kwargs, None, start, end)
    getattr(logger_built_without_event_loop, f"log_{outcome}_event")(kwargs, None, start, end)
    sync_sends.shutdown(wait=True)
    await logger_built_without_event_loop.async_send_batch()

    assert intake.call_count == 1
    assert len(json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]) == 1


@pytest.mark.asyncio
async def test_sync_hook_called_on_the_event_loop_batches_its_span_with_the_async_spans(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    sync_sends: ThreadPoolExecutor,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    failed_tool_call: Final = build_payload()
    failed_tool_call["litellm_call_id"] = "failed-mcp-tool-call"
    async_call: Final = build_payload()
    async_call["litellm_call_id"] = "async-chat-completion"
    async_call["litellm_params"] = {"acompletion": True}
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    end: Final = start + timedelta(seconds=2)

    logger_built_without_event_loop.log_failure_event(failed_tool_call, None, start, end)
    sync_sends.shutdown(wait=True)
    sends_from_the_hook: Final = intake.call_count
    await logger_built_without_event_loop.async_log_success_event(async_call, None, start, end)
    await logger_built_without_event_loop.async_send_batch()

    assert sends_from_the_hook == 0
    assert intake.call_count == 1
    assert len(json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second"), [("log", "async_log"), ("async_log", "log")])
async def test_call_whose_first_hook_could_not_build_its_span_is_still_sent_by_the_second_hook(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    first: str,
    second: str,
    sync_sends: ThreadPoolExecutor,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    kwargs: Final = build_payload()
    kwargs["litellm_call_id"] = "span-build-fails-once"
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    end: Final = start + timedelta(seconds=2)

    async def run_hook(name: str, hook_kwargs: dict[str, object]) -> None:
        result: Final = getattr(logger_built_without_event_loop, f"{name}_failure_event")(hook_kwargs, None, start, end)
        if name == "async_log":
            await result

    try:
        await run_hook(first, {key: value for key, value in kwargs.items() if key != "standard_logging_object"})
    except Exception:  # noqa: BLE001  # the sync hook raises to LiteLLM's logging, the async hook logs
        pass
    await run_hook(second, kwargs)
    sync_sends.shutdown(wait=True)
    await logger_built_without_event_loop.async_send_batch()

    assert intake.call_count == 1
    assert len(json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure"])
async def test_call_logged_through_the_sync_hook_first_is_not_sent_again_by_the_async_hook(
    logger_built_without_event_loop: DataDogLLMObsLogger,
    respx_mock: respx.MockRouter,
    outcome: str,
    sync_sends: ThreadPoolExecutor,
) -> None:
    intake: Final = respx_mock.post(INTAKE_URL).respond(202)
    logger_built_without_event_loop.async_client = httpx.AsyncClient()
    kwargs: Final = build_payload()
    kwargs["litellm_call_id"] = "failed-mcp-tool-call"
    start: Final = datetime(2026, 9, 1, 12, 0, 0)
    end: Final = start + timedelta(seconds=2)

    getattr(logger_built_without_event_loop, f"log_{outcome}_event")(kwargs, None, start, end)
    await getattr(logger_built_without_event_loop, f"async_log_{outcome}_event")(kwargs, None, start, end)
    sync_sends.shutdown(wait=True)
    await logger_built_without_event_loop.async_send_batch()

    assert intake.call_count == 1
    assert len(json.loads(intake.calls[0].request.content)["data"]["attributes"]["spans"]) == 1
