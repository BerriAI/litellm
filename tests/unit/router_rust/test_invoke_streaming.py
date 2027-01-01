import asyncio
import gc
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import Final
from unittest.mock import Mock

import httpx
import pytest

import litellm
from litellm._logging import CorrelationContextFilter
from litellm.exceptions import MidStreamFallbackError, RateLimitError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.responses.streaming_iterator import (
    BaseResponsesAPIStreamingIterator,
    partial_responses_incomplete_event_on_disconnect,
    provider_request_id_headers_of_responses_stream,
)
from litellm.router_rust.invoke.streaming import FallbackResponsesStreamWrapper, _extract_partial_responses_usage
from litellm.types.llms.openai import ResponseIncompleteEvent, ResponsesAPIResponse, ResponsesAPIStreamEvents
from litellm.types.utils import ModelResponseStream, Usage
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment, rate_limit, rust_core
from tests.unit.test_router.core.streaming_helpers import (
    MESSAGE_START,
    MESSAGES,
    Event,
    ScriptedResponsesStream,
    anthropic_stream,
    chat_stream,
    collect_bytes,
    collect_event_types,
    collect_texts,
    collect_texts_sync,
    drain_into,
    error_frame,
    responses_stream,
    text_delta,
)


def _incomplete_event(
    response_id: str, input_tokens: int, cached_tokens: int, response_cost: float | None
) -> ResponseIncompleteEvent:
    response: Final = ResponsesAPIResponse.model_validate(
        MappingProxyType(
            {
                "id": response_id,
                "object": "response",
                "created_at": 1,
                "status": "incomplete",
                "model": "claude-haiku-5-5",
                "output": (),
                "usage": MappingProxyType(
                    {
                        "input_tokens": input_tokens,
                        "input_tokens_details": MappingProxyType({"cached_tokens": cached_tokens}),
                        "output_tokens": 0,
                        "total_tokens": input_tokens,
                        "cost": response_cost,
                    }
                ),
            }
        )
    )
    if response_cost is not None:
        response.hidden_params["response_cost"] = response_cost
    return ResponseIncompleteEvent(type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE, response=response)


def _cut_stream(response_id: str, input_tokens: int, cached_tokens: int, response_cost: float | None) -> Mock:
    stream: Final = Mock(spec=BaseResponsesAPIStreamingIterator)
    stream.partial_response_on_disconnect = Mock(
        return_value=_incomplete_event(response_id, input_tokens, cached_tokens, response_cost)
    )
    return stream


_FIXED_MARGIN: Final = 0.001


def _priced_cut_stream(response_id: str, response_cost: float, logging_obj: LiteLLMLoggingObj) -> Mock:
    stream: Final = _cut_stream(response_id, 25, 0, response_cost)
    event: Final = stream.partial_response_on_disconnect.return_value

    def priced_partial() -> ResponseIncompleteEvent:
        logging_obj.set_cost_breakdown(
            input_cost=response_cost - _FIXED_MARGIN,
            output_cost=0.0,
            total_cost=response_cost,
            cost_for_built_in_tools_cost_usd_dollar=None,
            margin_fixed_amount=_FIXED_MARGIN,
            margin_total_amount=_FIXED_MARGIN,
        )
        return event

    stream.partial_response_on_disconnect = Mock(side_effect=priced_partial)
    stream.logging_obj = logging_obj
    return stream


def _logging_obj(call_id: str) -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="claude-haiku-5-5",
        messages=[],
        stream=True,
        call_type="aresponses",
        start_time=datetime.now(),
        litellm_call_id=call_id,
        function_id=call_id,
    )


@pytest.mark.parametrize("deployments_share_one_logging_object", [True, False])
def test_a_client_cut_after_a_fallback_charges_the_fixed_margin_once(deployments_share_one_logging_object: bool):
    primary_logging: Final = _logging_obj("primary")
    fallback_logging: Final = primary_logging if deployments_share_one_logging_object else _logging_obj("fallback")
    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(),
        attempt=Mock(),
        source_iterator=_priced_cut_stream("resp_primary", 0.00105, primary_logging),
    )
    wrapper.adopt_fallback_headers(_priced_cut_stream("resp_fallback", 0.0010325, fallback_logging))

    billed: Final = wrapper.partial_response_on_disconnect()

    assert billed is not None
    billed_cost: Final = (get_hidden_params(billed.response) or {}).get("response_cost")
    assert billed_cost == pytest.approx(0.00105 + 0.0010325 - _FIXED_MARGIN)
    assert billed.response.usage is not None
    assert billed.response.usage.cost == pytest.approx(billed_cost)
    assert primary_logging.cost_breakdown is not None
    assert primary_logging.cost_breakdown.get("total_cost") == pytest.approx(billed_cost)
    assert primary_logging.cost_breakdown.get("margin_total_amount") == pytest.approx(_FIXED_MARGIN)


def test_a_client_cut_after_a_fallback_bills_the_tokens_cache_reads_and_cost_of_both_deployments():
    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(), attempt=Mock(), source_iterator=_cut_stream("resp_primary", 25, 10, 0.0000025)
    )
    wrapper.adopt_fallback_headers(_cut_stream("resp_fallback", 30, 20, 0.000004))

    billed: Final = wrapper.partial_response_on_disconnect()

    assert billed is not None
    assert billed.response.id == "resp_fallback"
    assert billed.response.usage is not None
    assert billed.response.usage.input_tokens == 55
    assert billed.response.usage.input_tokens_details is not None
    assert billed.response.usage.input_tokens_details.cached_tokens == 30
    assert (get_hidden_params(billed.response) or {}).get("response_cost") == pytest.approx(0.0000065)


def test_a_client_cut_reports_the_provider_request_id_of_the_deployment_that_was_answering() -> None:
    def stream_with_id(request_id: str) -> Mock:
        stream: Final = Mock(spec=BaseResponsesAPIStreamingIterator)
        stream.provider_request_ids = Mock(return_value=httpx.Headers({"x-request-id": request_id}))
        return stream

    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(), attempt=Mock(), source_iterator=stream_with_id("req_primary")
    )
    before_fallback: Final = provider_request_id_headers_of_responses_stream(wrapper)
    wrapper.adopt_fallback_headers(stream_with_id("req_fallback"))
    after_fallback: Final = provider_request_id_headers_of_responses_stream(wrapper)

    assert before_fallback == {"x-request-id": "req_primary"}
    assert after_fallback == {"x-request-id": "req_fallback"}


def _billed_cost(event: ResponseIncompleteEvent | None) -> object:
    assert event is not None
    return (get_hidden_params(event.response) or {}).get("response_cost")


@pytest.mark.parametrize("unpriced_side", ["primary", "fallback"])
def test_a_client_cut_after_a_fallback_bills_an_unpriced_deployment_nothing_and_keeps_the_priced_breakdown(
    unpriced_side: str,
):
    primary_logging: Final = _logging_obj("primary")
    fallback_logging: Final = _logging_obj("fallback")
    stale: Final = 0.5
    unpriced_logging: Final = primary_logging if unpriced_side == "primary" else fallback_logging
    unpriced_logging.set_cost_breakdown(
        input_cost=stale, output_cost=0.0, total_cost=stale, cost_for_built_in_tools_cost_usd_dollar=None
    )
    unpriced: Final = _cut_stream(f"resp_{unpriced_side}", 25, 0, None)
    unpriced.logging_obj = unpriced_logging
    priced_logging: Final = fallback_logging if unpriced_side == "primary" else primary_logging
    priced: Final = _priced_cut_stream("resp_priced", 0.00105, priced_logging)
    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(),
        attempt=Mock(),
        source_iterator=unpriced if unpriced_side == "primary" else priced,
    )
    wrapper.adopt_fallback_headers(priced if unpriced_side == "primary" else unpriced)

    billed: Final = wrapper.partial_response_on_disconnect()

    assert billed is not None
    assert billed.response.usage is not None
    assert billed.response.usage.input_tokens == 50
    assert _billed_cost(billed) == pytest.approx(0.00105)
    assert primary_logging.cost_breakdown is not None
    assert primary_logging.cost_breakdown.get("total_cost") == pytest.approx(0.00105)


def test_a_client_cut_after_a_fallback_with_no_partial_bills_an_unpriced_first_deployment_nothing():
    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(), attempt=Mock(), source_iterator=_cut_stream("resp_primary", 25, 0, None)
    )
    fallback: Final = Mock(spec=BaseResponsesAPIStreamingIterator)
    fallback.partial_response_on_disconnect = Mock(return_value=None)
    wrapper.adopt_fallback_headers(fallback)

    billed: Final = wrapper.partial_response_on_disconnect()

    assert billed is not None
    assert billed.response.usage is not None
    assert billed.response.usage.input_tokens == 25
    assert _billed_cost(billed) == 0.0


def test_a_fallback_that_answered_without_a_stream_fills_no_missing_usage_counts():
    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(), attempt=Mock(), source_iterator=_cut_stream("resp_primary", 25, 0, None)
    )
    wrapper.adopt_fallback_headers(_incomplete_event("resp_fallback", 30, 0, None).response)

    assert wrapper.usage_with_missing_counts_filled({"input_tokens": 30, "output_tokens": None}) is None


_PRICE_PER_INPUT_TOKEN: Final = MappingProxyType({"primary-deployment": 1e-5, "fallback-deployment": 3e-6})
_CREATED: Final = "response.created"
_TEXT_DELTA: Final = "response.output_text.delta"


class _PricedOnTheSharedLogging(ScriptedResponsesStream):
    def __init__(
        self,
        events: Sequence[object],
        error: BaseException | None,
        logging_obj: LiteLLMLoggingObj,
        response_id: str,
        input_tokens: int | None,
    ) -> None:
        super().__init__(events, error, "d1", "anthropic", None)
        self.logging_obj = logging_obj
        self._response_id: Final = response_id
        self._input_tokens: Final = input_tokens

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        if self._input_tokens is None:
            return None
        cost: Final = self._input_tokens * _PRICE_PER_INPUT_TOKEN[self.logging_obj.model]
        self.logging_obj.set_cost_breakdown(
            input_cost=cost, output_cost=0.0, total_cost=cost, cost_for_built_in_tools_cost_usd_dollar=None
        )
        return _incomplete_event(self._response_id, self._input_tokens, 0, cost)


async def _read_until_the_fallbacks_text(stream: object) -> None:
    deltas: Final = (event async for event in stream if getattr(event, "type", None) == _TEXT_DELTA)  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # an async stream
    _ = await anext(deltas)
    _ = await anext(deltas)


def _shared_logging() -> LiteLLMLoggingObj:
    logging_obj: Final = _logging_obj("shared")
    logging_obj.model = "primary-deployment"
    return logging_obj


def _primary_cut_after_text(shared_logging: LiteLLMLoggingObj) -> object:
    cut: Final = MidStreamFallbackError(
        message="stream cut",
        model="d1",
        llm_provider="anthropic",
        original_exception=rate_limit(message="stream cut"),
        generated_content="hel",
        is_pre_first_chunk=False,
    )

    def primary(**_request: object) -> ScriptedResponsesStream:  # kwargs-ok: the host passes the request kwargs
        return _PricedOnTheSharedLogging(
            (Event(_CREATED), Event(_TEXT_DELTA, delta="hel")), cut, shared_logging, "resp_primary", 25
        )

    return primary


def _core_falling_back(host: ScriptedHost) -> object:
    return rust_core(
        host, model_list=[deployment("a", "a"), deployment("b", "b")], fallbacks=[{"a": ["b"]}], num_retries=0
    )


@pytest.mark.parametrize(
    ("reported_tokens", "buffered", "carried_tokens"),
    ((None, False, None), (0, False, 0), (7, False, 7), (7, True, None)),
)
async def test_bridge_fallback_only_carries_relayed_reported_usage_with_counting_disabled(
    monkeypatch: pytest.MonkeyPatch, reported_tokens: int | None, buffered: bool, carried_tokens: int | None
) -> None:
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": 0.001}})
    chat_stream: Final = await litellm.acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hello"}],
        mock_response="hello there",
        stream=True,
        api_key="test-key",
    )
    bridge: Final = LiteLLMCompletionStreamingIterator(
        model="gpt-4o-mini",
        litellm_custom_stream_wrapper=chat_stream,
        request_input="hello",
        responses_api_request={},
        custom_llm_provider="openai",
    )
    for _ in range(6):
        await bridge.__anext__()
    if reported_tokens is not None:
        usage: Final = Usage(prompt_tokens=0, completion_tokens=reported_tokens, total_tokens=reported_tokens)
        if buffered:
            bridge.litellm_custom_stream_wrapper.chunks.append(ModelResponseStream(choices=[], usage=usage))
        else:
            bridge.collected_chat_completion_chunks.append({"model": "gpt-4o-mini", "choices": [], "usage": usage})
    else:

        def fail_builder(*_args: object, **_kwargs: object) -> object:  # kwargs-ok: spies on untyped builder signature
            raise AssertionError("stream_chunk_builder should not run without reported usage")

        monkeypatch.setattr(litellm.main, "stream_chunk_builder", fail_builder)

    recovered: Final = _extract_partial_responses_usage(bridge)

    assert (None if recovered is None else recovered.output_tokens) == carried_tokens


@pytest.mark.parametrize("fallback_input_tokens", [30, None])
async def test_a_client_cut_after_a_fallback_bills_the_first_deployment_at_its_own_price(
    fallback_input_tokens: int | None,
):
    shared_logging: Final = _shared_logging()
    host: Final = ScriptedHost()

    def fallback(**_request: object) -> ScriptedResponsesStream:  # kwargs-ok: the host passes the request kwargs
        shared_logging.model = "fallback-deployment"
        return _PricedOnTheSharedLogging(
            (Event(_CREATED), Event(_TEXT_DELTA, delta="lo"), Event(_TEXT_DELTA, delta=" there")),
            None,
            shared_logging,
            "resp_fallback",
            fallback_input_tokens,
        )

    host.answer("openai/a", _primary_cut_after_text(shared_logging))
    host.answer("openai/b", fallback)
    stream: Final = await _core_falling_back(host).aresponses(model="a", input="hi", stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    await _read_until_the_fallbacks_text(stream)

    billed: Final = partial_responses_incomplete_event_on_disconnect(stream)

    expected: Final = 25 * _PRICE_PER_INPUT_TOKEN["primary-deployment"] + (
        0.0 if fallback_input_tokens is None else fallback_input_tokens * _PRICE_PER_INPUT_TOKEN["fallback-deployment"]
    )
    assert _billed_cost(billed) == pytest.approx(expected)
    assert shared_logging.cost_breakdown is not None
    assert shared_logging.cost_breakdown.get("total_cost") == pytest.approx(expected)
    await stream.aclose()  # pyright: ignore[reportUnknownMemberType]  # an async stream


def test_a_client_cut_while_the_fallback_connects_bills_the_first_deployment_at_its_own_price():
    shared_logging: Final = _shared_logging()
    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=Mock(),
        attempt=Mock(),
        source_iterator=_PricedOnTheSharedLogging((), None, shared_logging, "resp_primary", 25),
    )
    wrapper.hold_primary_partial()
    shared_logging.model = "fallback-deployment"

    billed: Final = wrapper.partial_response_on_disconnect()

    expected: Final = 25 * _PRICE_PER_INPUT_TOKEN["primary-deployment"]
    assert _billed_cost(billed) == pytest.approx(expected)
    assert shared_logging.cost_breakdown is not None
    assert shared_logging.cost_breakdown.get("total_cost") == pytest.approx(expected)


async def test_a_fallback_that_fails_after_a_cut_leaves_no_breakdown_from_the_first_deployments_partial():
    shared_logging: Final = _shared_logging()
    host: Final = ScriptedHost()
    host.answer("openai/a", _primary_cut_after_text(shared_logging))
    host.answer("openai/b", rate_limit(message="fallback down"))
    stream: Final = await _core_falling_back(host).aresponses(model="a", input="hi", stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method

    with pytest.raises(RateLimitError, match="stream cut"):
        async for _ in stream:  # pyright: ignore[reportUnknownVariableType]  # an async stream
            pass

    assert shared_logging.cost_breakdown is None


class _CountsPartialBuilds(_PricedOnTheSharedLogging):
    def __init__(self, error: MidStreamFallbackError, logging_obj: LiteLLMLoggingObj) -> None:
        super().__init__((Event(_CREATED), Event(_TEXT_DELTA, delta="hel")), error, logging_obj, "resp_primary", 25)
        self.partial_builds = 0

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        self.partial_builds += 1
        return super().partial_response_on_disconnect()


@pytest.mark.parametrize(("fallbacks", "partial_builds"), (([{"a": ["b"]}], 1), ([], 0)))
async def test_a_cut_responses_stream_builds_its_partial_only_when_a_fallback_can_answer(
    fallbacks: list[dict[str, list[str]]], partial_builds: int
) -> None:
    primary: Final = _CountsPartialBuilds(
        MidStreamFallbackError(
            message="stream cut",
            model="d1",
            llm_provider="anthropic",
            original_exception=rate_limit(message="stream cut"),
            generated_content="hel",
            is_pre_first_chunk=False,
        ),
        _shared_logging(),
    )
    host: Final = ScriptedHost()
    host.answer("openai/a", lambda **_request: primary)  # kwargs-ok: the host passes the request kwargs
    host.answer("openai/b", rate_limit(message="fallback down"))
    core: Final = rust_core(
        host, model_list=[deployment("a", "a"), deployment("b", "b")], fallbacks=fallbacks, num_retries=0
    )
    stream: Final = await core.aresponses(model="a", input="hi", stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method

    with pytest.raises(RateLimitError, match="stream cut"):
        async for _ in stream:  # pyright: ignore[reportUnknownVariableType]  # an async stream
            pass

    assert primary.partial_builds == partial_builds


class _RaisesForProviderErrorEvents(ScriptedResponsesStream):
    def __init__(self, events: Sequence[object]) -> None:
        super().__init__(events, None, "d1", "openai", None)
        self._raw_response_headers = MappingProxyType({})

    async def __anext__(self) -> object:
        event: Final = await super().__anext__()
        self._maybe_raise_for_error_event(event)
        return event


def _fails_with_client_error(code: str, *leading: Event) -> object:
    failed: Final = Event(
        "response.failed", response=Mock(error={"code": code, "message": "max_output_tokens is out of range"})
    )

    def primary(**_request: object) -> ScriptedResponsesStream:  # kwargs-ok: the host passes the request kwargs
        return _RaisesForProviderErrorEvents((*leading, failed))

    return primary


def _answers_hi(**_request: object) -> ScriptedResponsesStream:  # kwargs-ok: the host passes the request kwargs
    return ScriptedResponsesStream((Event(_CREATED), Event(_TEXT_DELTA, delta="hi")), None, "d2", "openai", None)


async def test_an_invalid_parameter_error_event_before_output_moves_to_the_fallback_group_without_a_retry() -> None:
    host: Final = ScriptedHost()
    host.answer("openai/a", _fails_with_client_error("InvalidParameter", Event(_CREATED)))
    host.answer("openai/b", _answers_hi)
    core: Final = rust_core(
        host, model_list=[deployment("a", "a"), deployment("b", "b")], fallbacks=[{"a": ["b"]}], num_retries=2
    )
    stream: Final = await core.aresponses(model="a", input="hi", stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    seen: Final[list[object]] = []  # mutable-ok: filled by drain_into

    await drain_into(stream, seen)

    assert [(getattr(event, "type", None), getattr(event, "delta", None)) for event in seen] == [
        (_CREATED, None),
        (_TEXT_DELTA, "hi"),
    ]
    assert host.deployments_called() == ["a", "b"]


@pytest.mark.parametrize(
    ("code", "leading", "fallbacks"),
    (
        ("InvalidParameter", (Event(_CREATED),), []),
        ("InvalidParameter", (Event(_CREATED), Event(_TEXT_DELTA, delta="hel")), [{"a": ["b"]}]),
        ("invalid_prompt", (Event(_CREATED),), [{"a": ["b"]}]),
    ),
    ids=("no_fallback_group", "after_output", "another_client_error_code"),
)
async def test_a_client_error_event_stays_a_bad_request_when_no_fallback_can_take_over(
    code: str, leading: tuple[Event, ...], fallbacks: list[dict[str, list[str]]]
) -> None:
    host: Final = ScriptedHost()
    host.answer("openai/a", _fails_with_client_error(code, *leading))
    core: Final = rust_core(
        host, model_list=[deployment("a", "a"), deployment("b", "b")], fallbacks=fallbacks, num_retries=2
    )
    stream: Final = await core.aresponses(model="a", input="hi", stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    seen: Final[list[object]] = []  # mutable-ok: filled by drain_into

    with pytest.raises(litellm.BadRequestError, match="max_output_tokens is out of range") as raised:
        await drain_into(stream, seen)

    assert raised.value.status_code == 400
    assert [getattr(event, "type", None) for event in seen] == [getattr(event, "type", None) for event in leading]
    assert host.deployments_called() == ["a"]


class _StreamThatOutlivesItsConsumer:
    def __init__(self) -> None:
        self.kept_open = False
        self.settled_with_drain: tuple[bool, ...] = ()

    def outlive_consumer_until_settled(self) -> None:
        self.kept_open = True

    async def settle_after_consumer_left(self, *, drain: bool) -> bool:
        self.settled_with_drain = (*self.settled_with_drain, drain)
        return drain


@pytest.mark.asyncio
async def test_a_cut_stream_served_by_its_primary_deployment_is_drained_to_the_provider_usage():
    source: Final = _StreamThatOutlivesItsConsumer()
    wrapper: Final = FallbackResponsesStreamWrapper(async_generator=Mock(), attempt=Mock(), source_iterator=source)

    wrapper.outlive_consumer_until_settled()
    drained: Final = await wrapper.settle_after_consumer_left(drain=True)

    assert source.kept_open is True
    assert (drained, source.settled_with_drain) == (True, (True,))


@pytest.mark.asyncio
async def test_a_cut_stream_that_fell_back_is_closed_so_both_deployments_keep_their_partial_bill():
    source: Final = _StreamThatOutlivesItsConsumer()
    wrapper: Final = FallbackResponsesStreamWrapper(async_generator=Mock(), attempt=Mock(), source_iterator=source)
    wrapper.adopt_fallback_headers(_cut_stream("resp_fallback", 30, 20, 0.000004))

    drained: Final = await wrapper.settle_after_consumer_left(drain=True)

    assert (drained, source.settled_with_drain) == (False, (False,))


class _FallbackEvents(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: Final[list[tuple[str, str]]] = []  # mutable-ok: the fallback events as they are logged

    async def log_success_fallback_event(
        self, original_model_group: str, kwargs: dict[str, object], original_exception: Exception
    ) -> None:
        self.events.append(("success", original_model_group))

    async def log_failure_fallback_event(
        self, original_model_group: str, kwargs: dict[str, object], original_exception: Exception
    ) -> None:
        self.events.append(("failure", original_model_group))


async def _read_until_it_breaks(stream: object) -> None:
    with pytest.raises(RateLimitError, match="stream cut"):
        _ = await collect_texts(stream)


async def _leave_after_the_first_chunk(stream: object) -> None:
    _ = await anext(aiter(stream))  # pyright: ignore[reportArgumentType, reportUnknownVariableType]  # an async stream
    await stream.aclose()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # see above


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback_stream", "read", "logged"),
    (
        (chat_stream("served"), collect_texts, "success"),
        (chat_stream("hel", error=rate_limit(message="stream cut")), _read_until_it_breaks, "failure"),
        (chat_stream("hel", "lo"), _leave_after_the_first_chunk, "success"),
    ),
)
async def test_a_streamed_fallback_is_logged_once_its_stream_ends_as_the_stream_turned_out(
    monkeypatch: pytest.MonkeyPatch,
    fallback_stream: Callable[..., object],
    read: Callable[[object], Awaitable[object]],
    logged: str,
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", fallback_stream)

    stream: Final = await _core_falling_back(host).acompletion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    assert events.events == []
    _ = await read(stream)
    await stream.aclose()  # pyright: ignore[reportUnknownMemberType]  # an async stream

    assert events.events == [(logged, "a")]


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_first", (False, True))
async def test_a_streamed_fallback_nobody_reads_is_logged_as_successful_once_it_is_dropped(
    monkeypatch: pytest.MonkeyPatch, closed_first: bool
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", chat_stream("served"))

    stream: Final = await _core_falling_back(host).acompletion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    if closed_first:
        await stream.aclose()  # pyright: ignore[reportUnknownMemberType]  # an async stream
    del stream
    host.raised.clear()
    _ = gc.collect()
    await asyncio.sleep(0)

    assert events.events == [("success", "a")]


def test_a_sync_streamed_fallback_nobody_reads_is_logged_as_successful_once_it_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", chat_stream("served", sync=True))

    stream: Final = _core_falling_back(host).completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    del stream
    host.raised.clear()
    _ = gc.collect()

    assert events.events == [("success", "a")]


def test_a_streamed_fallback_dropped_between_runs_leaves_the_callers_event_loop_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", chat_stream("hel", "lo"))
    core: Final = _core_falling_back(host)

    async def left_after_the_first_chunk() -> object:
        stream: Final = await core.acompletion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
        _ = await anext(aiter(stream))  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # an async stream
        return stream  # pyright: ignore[reportUnknownVariableType]  # see above

    callers_loop: Final = asyncio.new_event_loop()
    asyncio.set_event_loop(callers_loop)
    try:
        stream = callers_loop.run_until_complete(left_after_the_first_chunk())
        del stream
        host.raised.clear()
        _ = gc.collect()

        assert events.events == [("success", "a")]
        assert asyncio.get_event_loop() is callers_loop
    finally:
        asyncio.set_event_loop(None)
        callers_loop.close()


@pytest.mark.parametrize(
    ("fallback_stream", "logged"),
    (
        (chat_stream("served", sync=True), "success"),
        (chat_stream("hel", error=rate_limit(message="stream cut"), sync=True), "failure"),
    ),
)
def test_a_sync_streamed_fallback_is_logged_once_its_stream_ends_as_the_stream_turned_out(
    monkeypatch: pytest.MonkeyPatch, fallback_stream: Callable[..., object], logged: str
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", fallback_stream)

    stream: Final = _core_falling_back(host).completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
    assert events.events == []
    if logged == "success":
        assert collect_texts_sync(stream) == "served"
    else:
        with pytest.raises(RateLimitError, match="stream cut"):
            _ = collect_texts_sync(stream)

    assert events.events == [(logged, "a")]


async def _open_messages(core: object) -> object:
    return await core.aanthropic_messages(model="a", messages=MESSAGES, max_tokens=5, stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method


async def _open_responses(core: object) -> object:
    return await core.aresponses(model="a", input="hi", stream=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback_stream", "open_stream", "read", "logged"),
    (
        (anthropic_stream(MESSAGE_START, text_delta("x")), _open_messages, collect_bytes, "success"),
        (anthropic_stream(MESSAGE_START, text_delta("x"), error_frame()), _open_messages, collect_bytes, "failure"),
        (
            anthropic_stream(MESSAGE_START, text_delta("x"), error_frame()[:30], error_frame()[30:]),
            _open_messages,
            collect_bytes,
            "failure",
        ),
        (anthropic_stream(error_frame()[:30], error_frame()[30:]), _open_messages, collect_bytes, "failure"),
        (
            responses_stream(Event(_CREATED), Event(_TEXT_DELTA, delta="x")),
            _open_responses,
            collect_event_types,
            "success",
        ),
        (
            responses_stream(Event(_CREATED), Event(_TEXT_DELTA, delta="x"), Event("response.failed")),
            _open_responses,
            collect_event_types,
            "failure",
        ),
    ),
)
async def test_a_streamed_fallback_that_sends_the_caller_an_error_event_is_logged_as_failed(
    monkeypatch: pytest.MonkeyPatch,
    fallback_stream: Callable[..., object],
    open_stream: Callable[[object], Awaitable[object]],
    read: Callable[[object], Awaitable[object]],
    logged: str,
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", fallback_stream)

    stream: Final = await open_stream(_core_falling_back(host))
    assert events.events == []
    _ = await read(stream)

    assert events.events == [(logged, "a")]


@pytest.mark.asyncio
async def test_a_streamed_fallback_whose_retry_sends_the_caller_an_error_event_is_logged_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: Final = _FallbackEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer(
        "openai/b", anthropic_stream(error_frame()), anthropic_stream(MESSAGE_START, text_delta("x"), error_frame())
    )
    core: Final = rust_core(
        host, model_list=[deployment("a", "a"), deployment("b", "b")], fallbacks=[{"a": ["b"]}], num_retries=1
    )

    frames: Final = await collect_bytes(await _open_messages(core))

    assert frames[-1] == error_frame()
    assert events.events == [("failure", "a")]


_ROUTER_LOGGER: Final = "LiteLLM Router"


@pytest.fixture
def correlated_router_lines(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> Callable[[], tuple[tuple[str, str | None, str | None], ...]]:
    """The router's log lines with the session and trace id each one carries."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    correlation: Final = CorrelationContextFilter()
    caplog.handler.addFilter(correlation)
    caplog.set_level(logging.DEBUG, logger=_ROUTER_LOGGER)

    def lines() -> tuple[tuple[str, str | None, str | None], ...]:
        return tuple(
            (record.getMessage(), record.__dict__.get("session_id"), record.__dict__.get("trace_id"))
            for record in caplog.records
            if record.name == _ROUTER_LOGGER
        )

    return lines


async def _complete_correlated(core: object, name: str, *, stream: bool = False) -> object:
    ids: Final = {"litellm_session_id": f"session-{name}", "litellm_trace_id": f"trace-{name}"}
    return await core.acompletion(model="a", messages=MESSAGES, stream=stream, **ids)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method


async def test_every_router_line_of_a_failed_fallback_carries_the_request_ids(
    correlated_router_lines: Callable[[], tuple[tuple[str, str | None, str | None], ...]],
) -> None:
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", rate_limit())

    with pytest.raises(RateLimitError):
        _ = await _complete_correlated(_core_falling_back(host), "1")

    lines: Final = correlated_router_lines()
    assert any("fallback" in message.lower() for message, _, _ in lines)
    assert {(session_id, trace_id) for _, session_id, trace_id in lines} == {("session-1", "trace-1")}


async def test_the_request_ids_are_gone_from_the_log_context_once_the_router_call_ends(
    correlated_router_lines: Callable[[], tuple[tuple[str, str | None, str | None], ...]],
) -> None:
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", rate_limit())
    with pytest.raises(RateLimitError):
        _ = await _complete_correlated(_core_falling_back(host), "1")

    logging.getLogger(_ROUTER_LOGGER).error("a later line")

    assert correlated_router_lines()[-1] == ("a later line", None, None)


async def test_concurrent_requests_keep_their_own_ids_on_router_lines(
    correlated_router_lines: Callable[[], tuple[tuple[str, str | None, str | None], ...]],
) -> None:
    host: Final = ScriptedHost()
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", rate_limit())
    core: Final = _core_falling_back(host)

    results: Final = await asyncio.gather(
        *(_complete_correlated(core, name) for name in ("1", "2")),
        return_exceptions=True,
    )

    assert all(isinstance(result, RateLimitError) for result in results)
    assert {(session_id, trace_id) for _, session_id, trace_id in correlated_router_lines()} == {
        ("session-1", "trace-1"),
        ("session-2", "trace-2"),
    }


async def test_a_streamed_fallback_that_also_fails_logs_with_the_request_ids(
    correlated_router_lines: Callable[[], tuple[tuple[str, str | None, str | None], ...]],
) -> None:
    host: Final = ScriptedHost()
    host.answer("openai/a", chat_stream("text", error=rate_limit(), fail_after=1, leading_role_chunk=True))
    host.answer("openai/b", rate_limit())
    stream: Final = await _complete_correlated(_core_falling_back(host), "1", stream=True)

    with pytest.raises(RateLimitError):
        await collect_texts(stream)

    failed: Final = tuple(line for line in correlated_router_lines() if "allback also failed" in line[0])
    assert failed
    assert {(session_id, trace_id) for _, session_id, trace_id in failed} == {("session-1", "trace-1")}
