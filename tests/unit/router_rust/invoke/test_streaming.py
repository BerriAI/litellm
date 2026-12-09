import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from types import MappingProxyType, SimpleNamespace
from typing import Final

import anyio
import pytest
import pytest_asyncio

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.router_config import build_router_config
from litellm.router_python_host import python_host
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import (
    StreamAttempt,
    _chat_cache_read_tokens,
    _chat_total_tokens,
    _logged_cache_read_tokens,
    _responses_usage,
    _until_first_output,
    _usage_cache_read_tokens,
    _usage_total_tokens,
    wrap_anthropic_stream,
)
from litellm.types.utils import GenericStreamingChunk


class _ManualClock:
    __slots__ = ("now",)

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    async def elapse(self, seconds: float) -> None:
        steps: Final = max(1, round(seconds / 0.01))
        for _ in range(steps):
            self.now += seconds / steps
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            await asyncio.sleep(0)


@pytest_asyncio.fixture(loop_scope="function")
async def stream_clock(monkeypatch: pytest.MonkeyPatch) -> _ManualClock:
    loop: Final = asyncio.get_running_loop()
    clock: Final = _ManualClock(loop.time())
    monkeypatch.setattr(loop, "time", clock)
    return clock


def _expired() -> MidStreamFallbackError:
    return MidStreamFallbackError(
        message="no output",
        model="test",
        llm_provider="openai",
        is_pre_first_chunk=True,
        original_exception=litellm.Timeout(message="no output", model="test", llm_provider="openai"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("already_expired", (False, True), ids=("H1-wait", "H5-expired"))
async def test_first_output_deadline_raises_provider_timeout(stream_clock: _ManualClock, already_expired: bool) -> None:
    async def source() -> AsyncIterator[str]:
        await stream_clock.elapse(0.2)
        yield "output"

    started: Final = anyio.current_time()
    deadline: Final = started + (-0.1 if already_expired else 0.1)
    with pytest.raises(MidStreamFallbackError) as raised:
        _ = tuple([item async for item in _until_first_output(source(), deadline, bool, _expired)])
    assert raised.value.is_pre_first_chunk is True
    assert isinstance(raised.value.original_exception, litellm.Timeout)
    assert stream_clock() - started == (0.0 if already_expired else pytest.approx(0.1, abs=0.02))


@pytest.mark.asyncio
async def test_lifecycle_items_do_not_reset_first_output_deadline(stream_clock: _ManualClock) -> None:
    async def source() -> AsyncIterator[str]:
        for _ in range(5):
            await stream_clock.elapse(0.04)
            yield "lifecycle"

    items: Final = _until_first_output(source(), anyio.current_time() + 0.1, lambda item: item == "output", _expired)
    assert await anext(items) == "lifecycle"
    assert await anext(items) == "lifecycle"
    with pytest.raises(MidStreamFallbackError):
        await anext(items)


@pytest.mark.asyncio
async def test_first_output_disables_deadline_for_remaining_items(stream_clock: _ManualClock) -> None:
    async def source() -> AsyncIterator[str]:
        yield "output"
        await stream_clock.elapse(0.3)
        yield "later"

    assert tuple(
        [item async for item in _until_first_output(source(), anyio.current_time() + 0.1, bool, _expired)]
    ) == (
        "output",
        "later",
    )


@pytest.mark.asyncio
async def test_empty_source_ends_without_timeout(stream_clock: _ManualClock) -> None:
    async def source() -> AsyncIterator[str]:
        for item in ():
            yield item

    assert (
        tuple([item async for item in _until_first_output(source(), anyio.current_time() + 0.1, bool, _expired)]) == ()
    )


@pytest.fixture
def stream_attempt() -> Iterator[StreamAttempt]:
    core: Final = RustCore.build(build_router_config(MappingProxyType({"model_list": []})), python_host)
    yield StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    core.retire()


@pytest.mark.asyncio
async def test_a_deeply_nested_line_with_a_usage_key_does_not_end_the_messages_stream(stream_attempt: StreamAttempt):
    frames: Final = (
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":' + b"[" * 100_000 + b"]" * 100_000 + b"}\n\n",
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":5}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    async def upstream() -> AsyncIterator[bytes]:
        for frame in frames:
            yield frame

    relayed: Final = b"".join([chunk async for chunk in wrap_anthropic_stream(stream_attempt, upstream())])

    assert relayed == b"".join(frames)


@pytest.mark.parametrize("separator", [b"", b" "], ids=["no_space_after_colon", "space_after_colon"])
@pytest.mark.asyncio
async def test_messages_text_deltas_reach_the_client_as_they_arrive_while_a_retry_can_take_over(separator: bytes):
    def frame(event: bytes, data: bytes) -> bytes:
        return b"event:" + separator + event + b"\ndata: " + data + b"\n\n"

    deltas: Final = tuple(
        frame(
            b"content_block_delta",
            b'{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"t%d"}}' % index,
        )
        for index in range(3)
    )
    frames: Final = (
        frame(b"message_start", b'{"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":7}}}'),
        frame(b"ping", b'{"type":"ping"}'),
        *deltas,
        frame(b"message_stop", b'{"type":"message_stop"}'),
    )
    sent_upstream: Final[list[bytes]] = []  # mutable-ok: records what the provider had sent when each chunk was relayed

    async def upstream() -> AsyncIterator[bytes]:
        for item in frames:
            sent_upstream.append(item)
            yield item

    core: Final = RustCore.build(
        build_router_config(
            MappingProxyType(
                {
                    "model_list": [{"model_name": "claude", "litellm_params": {"model": "anthropic/claude"}}],
                    "num_retries": 1,
                }
            )
        ),
        python_host,
    )
    attempt: Final = StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    try:
        assert attempt.policy().get("can_retry") is True, attempt.policy()
        relayed: Final = [(chunk, len(sent_upstream)) async for chunk in wrap_anthropic_stream(attempt, upstream())]
    finally:
        core.retire()

    assert b"".join(chunk for chunk, _ in relayed) == b"".join(frames)
    assert relayed[0] == (frames[0], 1), relayed
    sent_when_delta_relayed: Final = {
        delta: next(sent for chunk, sent in relayed if delta in chunk) for delta in deltas
    }
    assert sent_when_delta_relayed == {delta: frames.index(delta) + 1 for delta in deltas}, relayed


_CACHED_USAGE: Final = MappingProxyType(
    {"input_tokens": 45, "input_tokens_details": {"cached_tokens": 30}, "output_tokens": 5, "total_tokens": 50}
)


def _responses_terminal_event(usage: object) -> SimpleNamespace:
    return SimpleNamespace(type="response.completed", response=SimpleNamespace(usage=usage))


@pytest.mark.parametrize(
    ("last", "source"),
    [
        pytest.param(_responses_terminal_event(dict(_CACHED_USAGE)), None, id="on-the-terminal-event"),
        pytest.param(
            SimpleNamespace(type="response.output_text.delta"),
            SimpleNamespace(completed_response=_responses_terminal_event(dict(_CACHED_USAGE))),
            id="on-the-completed-response-the-source-kept",
        ),
    ],
)
def test_a_finished_responses_stream_reports_the_cache_reads_of_the_usage_its_total_comes_from(
    last: object, source: object
) -> None:
    usage: Final = _responses_usage(last, source)

    assert (_usage_total_tokens(usage), _usage_cache_read_tokens(usage)) == (50, 30)


def test_a_finished_chat_stream_reports_the_cache_reads_of_the_usage_its_hidden_params_carry() -> None:
    hidden_usage: Final = {
        "prompt_tokens": 45,
        "completion_tokens": 5,
        "total_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 30},
    }
    last: Final = SimpleNamespace(usage=None, _hidden_params={"usage": hidden_usage})

    assert (_chat_total_tokens(last), _chat_cache_read_tokens(last)) == (50, 30)


def test_a_drained_stream_reports_the_cache_reads_of_the_logged_payload_its_total_comes_from() -> None:
    logged: Final = {
        "total_tokens": 50,
        "metadata": {
            "usage_object": {
                "prompt_tokens": 45,
                "completion_tokens": 5,
                "total_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 30},
            }
        },
    }

    assert (_usage_total_tokens(logged), _logged_cache_read_tokens(logged)) == (50, 30)


def test_a_provider_usage_record_cannot_pass_a_nested_usage_object_off_as_its_cache_reads() -> None:
    impersonating: Final = {
        "prompt_tokens": 45,
        "completion_tokens": 5,
        "total_tokens": 50,
        "metadata": {
            "usage_object": {
                "prompt_tokens": 45,
                "completion_tokens": 5,
                "total_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 45},
            }
        },
    }

    assert _usage_cache_read_tokens(impersonating) == 0


def test_a_usage_record_the_normalizer_cannot_read_takes_no_cache_reads_off() -> None:
    malformed: Final = {
        "input_tokens": 15,
        "output_tokens": 5,
        "cache_read_input_tokens": 30,
        "cache_creation_input_tokens": "many",
    }

    assert _usage_cache_read_tokens(malformed) == 0


def test_a_usage_record_whose_cache_read_reports_disagree_takes_the_smallest_off() -> None:
    disagreeing: Final = {
        "input_tokens": 45,
        "input_tokens_details": {"cached_tokens": 0},
        "prompt_tokens_details": {"cached_tokens": 30},
        "output_tokens": 5,
        "total_tokens": 50,
    }

    assert _usage_cache_read_tokens(disagreeing) == 0


class _ProviderStreamHeldOpen(litellm.CustomLLM):
    def __init__(self, released: threading.Event) -> None:
        super().__init__()
        self._released: Final = released

    def streaming(self, *args: object, **kwargs: object) -> Iterator[GenericStreamingChunk]:
        try:
            yield GenericStreamingChunk(text="hello ", is_finished=False, finish_reason="", index=0)
            yield GenericStreamingChunk(text="world", is_finished=True, finish_reason="stop", index=0)
        finally:
            self._released.set()


@pytest.mark.parametrize("closes_by", ("close", "with_block"))
def test_a_sync_router_stream_closed_before_its_first_read_releases_the_provider_stream(
    monkeypatch: pytest.MonkeyPatch, closes_by: str
) -> None:
    released: Final = threading.Event()
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "held-open-provider", "custom_handler": _ProviderStreamHeldOpen(released)}],
    )
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    router: Final = litellm.Router(
        model_list=[{"model_name": "held", "litellm_params": {"model": "held-open-provider/model"}}]
    )
    stream: Final = router.completion(model="held", messages=[{"role": "user", "content": "hi"}], stream=True)
    assert isinstance(stream, litellm.CustomStreamWrapper)
    assert not released.is_set()

    if closes_by == "close":
        stream.close()
    else:
        with stream:
            pass

    assert released.is_set()
    assert list(stream) == []
