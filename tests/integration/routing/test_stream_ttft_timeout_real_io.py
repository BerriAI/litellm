import json
import threading
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.utils import ModelResponseStream
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service
from tests.unit.test_router.core.streaming_helpers import request_logging


class _AttemptLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[tuple[object, object, object], ...] = ()
        self.failures: tuple[tuple[object, str], ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.successes = (
            *self.successes,
            (payload.get("model_id"), payload.get("prompt_tokens"), payload.get("completion_tokens")),
        )

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.failures = (*self.failures, (payload.get("model_id"), type(kwargs.get("exception")).__name__))


class _SyncAttemptLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[object, ...] = ()
        self.failures: tuple[tuple[object, str], ...] = ()
        self.served: Final = threading.Event()

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.successes = (*self.successes, payload.get("model_id"))
        self.served.set()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        self.failures = (*self.failures, (payload.get("model_id"), type(kwargs.get("exception")).__name__))


def _messages_answer(text: str, input_tokens: int) -> tuple[tuple[str, Mapping[str, object]], ...]:
    events: Final = (
        (
            "message_start",
            {
                "message": {
                    "id": f"msg-{text}",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "usage": {"input_tokens": input_tokens, "output_tokens": 1},
                }
            },
        ),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}}),
        ("message_stop", {}),
    )
    return tuple((kind, {"type": kind, **fields}) for kind, fields in events)


def _deployment(name: str, api_base: str, deadline: Mapping[str, float]) -> Mapping[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": f"anthropic/ttft-{name}", "api_key": "fake", "api_base": api_base, **deadline},
        "model_info": {"id": f"ttft-{name}", "supported_endpoints": ["/v1/messages"]},
    }


@pytest.mark.asyncio
async def test_a_messages_stream_cut_at_its_first_output_deadline_after_message_start_logs_only_the_fallback_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    attempt_log: Final = _AttemptLog()
    monkeypatch.setattr(litellm, "_async_success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "_async_failure_callback", [attempt_log])
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_messages_answer("primary", 500), chunked=True, cut_after=1, cut_delay=30)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = await router.aanthropic_messages(
            model="primary",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
            stream=True,
            litellm_logging_obj=request_logging("primary"),
        )
        lines: Final = b"".join([frame async for frame in stream]).decode().split("\n")
        await GLOBAL_LOGGING_WORKER.flush()
    events: Final = tuple(json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: "))
    assert "".join(event["delta"]["text"] for event in events if event["type"] == "content_block_delta") == "fallback"
    assert attempt_log.successes == (("ttft-fallback", 50, 7),)
    assert attempt_log.failures == (("ttft-primary", "Timeout"),)


def _held_by_pings(text: str, input_tokens: int, pings: int) -> tuple[tuple[str, Mapping[str, object]], ...]:
    answer: Final = _messages_answer(text, input_tokens)
    return (answer[0], *((("ping", {"type": "ping"}),) * pings), *answer[1:])


def _chunk_text(chunk: object) -> str:
    assert isinstance(chunk, ModelResponseStream), chunk
    return "".join(choice.delta.content or "" for choice in chunk.choices)


def test_a_sync_chat_stream_held_by_pings_past_its_first_output_deadline_is_served_by_the_fallback() -> None:
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_held_by_pings("primary", 500, 11), chunked=True, chunk_delay=0.25)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = router.completion(
            model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
        )
        text: Final = "".join(_chunk_text(chunk) for chunk in stream)
        models: Final = tuple((as_str_mapping(request.body) or {}).get("model") for request in server.requests)
        assert (text, models) == ("fallback", ("ttft-primary", "ttft-fallback")), (
            f"the primary's first output comes 3s after its 1s stream_ttft_timeout, got {text!r} from {models}"
        )


@pytest.mark.asyncio
async def test_a_text_completion_stream_held_by_pings_past_its_first_output_deadline_is_served_by_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    attempt_log: Final = _AttemptLog()
    monkeypatch.setattr(litellm, "_async_success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "_async_failure_callback", [attempt_log])
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_held_by_pings("primary", 500, 11), chunked=True, chunk_delay=0.25)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = await router.atext_completion(
            model="primary",
            prompt="hi",
            max_tokens=10,
            stream=True,
            litellm_logging_obj=request_logging("primary"),
        )
        text: Final = "".join([chunk.choices[0].text or "" async for chunk in stream])
        await GLOBAL_LOGGING_WORKER.flush()
        models: Final = tuple((as_str_mapping(request.body) or {}).get("model") for request in server.requests)
    assert (text, models) == ("fallback", ("ttft-primary", "ttft-fallback")), (
        f"the primary's first output comes 3s after its 1s stream_ttft_timeout, got {text!r} from {models}"
    )
    assert attempt_log.failures == (("ttft-primary", "Timeout"),)


def test_a_sync_chat_stream_cut_at_its_first_output_deadline_logs_one_primary_timeout_and_the_fallback_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt_log: Final = _SyncAttemptLog()
    monkeypatch.setattr(litellm, "success_callback", [attempt_log])
    monkeypatch.setattr(litellm, "failure_callback", [attempt_log])
    with recording_service() as server:
        server.expected_requests = 2
        server.enqueue(
            ResponseSpec(body=None, events=_held_by_pings("primary", 500, 11), chunked=True, chunk_delay=0.25)
        )
        server.enqueue(ResponseSpec(body=None, events=_messages_answer("fallback", 50), chunked=True))
        router: Final = Router(
            model_list=[
                _deployment("primary", server.base_url, {"stream_ttft_timeout": 1}),
                _deployment("fallback", server.base_url, {}),
            ],
            fallbacks=[{"primary": ["fallback"]}],
            num_retries=0,
        )
        stream: Final = router.completion(
            model="primary", messages=[{"role": "user", "content": "hi"}], max_tokens=10, stream=True
        )
        text: Final = "".join(_chunk_text(chunk) for chunk in stream)
        assert attempt_log.served.wait(timeout=10)
    assert text == "fallback"
    assert attempt_log.successes == ("ttft-fallback",)
    assert attempt_log.failures == (("ttft-primary", "Timeout"),)
