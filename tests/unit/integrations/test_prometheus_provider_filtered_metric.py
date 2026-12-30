import datetime
from collections.abc import Generator, Iterator, Mapping
from types import MappingProxyType
from typing import Final

import pytest
from prometheus_client import REGISTRY
from prometheus_client.samples import Sample

import litellm
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.internal_call_metadata import (
    BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN,
    BACKGROUND_RESPONSE_STATUS_POLL_CALL_ORIGIN,
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import Choices, Message, ModelResponse, TextChoices, TextCompletionResponse

METRIC: Final = "litellm_provider_filtered_responses_total"


def _clear_registry() -> None:
    for collector in tuple(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # the client keeps no public list
        REGISTRY.unregister(collector)


@pytest.fixture(autouse=True)
def fresh_registry() -> Generator[None]:
    _clear_registry()
    yield
    _clear_registry()


def _choice(finish_reason: str, fields: Mapping[str, object] | None = None, index: int = 0) -> Choices:
    return Choices(
        finish_reason=finish_reason,
        index=index,
        message=Message(content=None),
        provider_specific_fields=dict(fields) if fields is not None else None,
    )


def _chat(*choices: Choices) -> ModelResponse:
    return ModelResponse(choices=list(choices))


def _responses(status: str, incomplete_reason: str | None, background: bool = False) -> ResponsesAPIResponse:
    return ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 1,
            "output": [],
            "status": status,
            "background": background,
            "incomplete_details": {"reason": incomplete_reason} if incomplete_reason is not None else None,
        }
    )


def _unvalidated_responses(incomplete_reason: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse.model_construct(
        id="resp_1", status="incomplete", incomplete_details={"reason": incomplete_reason}
    )


async def _log_success(
    response: object,
    cache_hit: bool | None = False,
    call_type: str = "acompletion",
    metadata: Mapping[str, object] = MappingProxyType({}),
) -> None:
    now: Final = datetime.datetime(2026, 1, 1)
    payload: Final = {
        "id": "t",
        "call_type": call_type,
        "response_cost": 0.0,
        "status": "success",
        "total_tokens": 9,
        "prompt_tokens": 9,
        "completion_tokens": 0,
        "model_id": "dep-1",
        "model_group": "public-name",
        "api_base": "https://example.com",
        "custom_llm_provider": "vertex_ai",
        "request_tags": [],
        "cache_hit": cache_hit,
        "stream": False,
        "model_parameters": {},
        "metadata": {
            "user_api_key_hash": "h",
            "user_api_key_alias": "a",
            "user_api_key_team_id": "t",
            "user_api_key_team_alias": "ta",
            "user_api_key_user_id": "u",
            "user_api_key_user_email": "e@x.com",
        },
        "hidden_params": {"litellm_overhead_time_ms": None, "additional_headers": None},
    }
    kwargs: Final = {
        "model": "gemini-3.8-flash",
        "litellm_params": {"metadata": dict(metadata)},
        "standard_logging_object": payload,
        "start_time": now,
        "end_time": now,
    }
    await PrometheusLogger().async_log_success_event(kwargs, response, now, now)


def _samples() -> Iterator[Sample]:
    for metric in REGISTRY.collect():
        yield from metric.samples


def _counted() -> Mapping[tuple[tuple[str, str], ...], float]:
    return {tuple(sorted(sample.labels.items())): sample.value for sample in _samples() if sample.name == METRIC}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "reason"),
    (
        pytest.param(
            _chat(_choice("content_filter", {"block_reason": "PROHIBITED_CONTENT"})),
            "PROHIBITED_CONTENT",
            id="prompt-block",
        ),
        pytest.param(
            _chat(_choice("content_filter", {"block_reason": "MODEL_ARMOR"})), "MODEL_ARMOR", id="prompt-only-block"
        ),
        pytest.param(_chat(_choice("SAFETY")), "SAFETY", id="flagged-candidate"),
        pytest.param(_chat(_choice("refusal")), "refusal", id="refusal"),
        pytest.param(
            _chat(_choice("tool_calls", {"native_finish_reason": "SAFETY"})), "SAFETY", id="flagged-after-a-tool-call"
        ),
        pytest.param(_chat(_choice("stop"), _choice("SPII", index=1)), "SPII", id="only-the-second-choice"),
        pytest.param(_chat(_choice("SAFETY"), _choice("SPII", index=1)), "SAFETY", id="two-choices-count-once"),
        pytest.param(
            _chat(_choice("content_filter", {"block_reason": "made-up-by-the-provider"})),
            "content_filter",
            id="unknown-reason-stays-bounded",
        ),
        pytest.param(
            _chat(_choice("content_filter", {"block_reason": ["SAFETY"]})), "content_filter", id="malformed-reason"
        ),
        pytest.param(
            TextCompletionResponse(choices=[TextChoices(finish_reason="content_filter", index=0, text="")]),
            "content_filter",
            id="text-completion",
        ),
        pytest.param(_responses("incomplete", "content_filter"), "content_filter", id="responses-api"),
        pytest.param(_unvalidated_responses("content_filter"), "content_filter", id="responses-api-unvalidated"),
    ),
)
async def test_a_filtered_response_is_counted_once_under_a_known_reason(response: object, reason: str) -> None:
    await _log_success(response)
    assert _counted() == {
        (("api_provider", "vertex_ai"), ("model", "gemini-3.8-flash"), ("reason", reason)): 1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "cache_hit"),
    (
        pytest.param(_chat(_choice("stop")), False, id="stop"),
        pytest.param(_chat(_choice("MAX_TOKENS")), False, id="length"),
        pytest.param(_chat(_choice("MALFORMED_FUNCTION_CALL")), False, id="malformed-call"),
        pytest.param(_responses("completed", None), False, id="responses-completed"),
        pytest.param(_responses("incomplete", "max_output_tokens"), False, id="responses-out-of-tokens"),
        pytest.param(_unvalidated_responses("max_output_tokens"), False, id="responses-out-of-tokens-unvalidated"),
        pytest.param(None, False, id="no-response"),
        pytest.param(_chat(_choice("SAFETY")), True, id="replayed-from-the-litellm-cache"),
    ),
)
async def test_a_response_no_provider_filtered_is_not_counted(response: object, cache_hit: bool) -> None:
    await _log_success(response, cache_hit)
    assert _counted() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("background", "origin", "counted"),
    (
        pytest.param(False, None, False, id="read-back-of-a-counted-response"),
        pytest.param(True, BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN, True, id="first-result-of-a-background-response"),
        pytest.param(True, BACKGROUND_RESPONSE_STATUS_POLL_CALL_ORIGIN, False, id="background-status-poll"),
    ),
)
async def test_a_stored_response_is_counted_where_its_spend_is(
    background: bool, origin: str | None, counted: bool
) -> None:
    await _log_success(
        _responses("incomplete", "content_filter", background=background),
        call_type="aget_responses",
        metadata={INTERNAL_CALL_ORIGIN_METADATA_KEY: origin} if origin is not None else {},
    )
    assert tuple(_counted().values()) == ((1,) if counted else ())


@pytest.mark.asyncio
async def test_a_filtered_response_keeps_its_token_metrics_when_every_label_is_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["model", "api_provider", "reason"])
    await _log_success(_chat(_choice("content_filter")))
    totals: Final = {
        sample.name: sample.value
        for sample in _samples()
        if sample.name in (METRIC, "litellm_total_tokens_metric_total")
    }
    assert totals == {METRIC: 1, "litellm_total_tokens_metric_total": 9}
