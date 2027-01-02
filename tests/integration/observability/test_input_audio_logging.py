import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

from litellm._logging import format_base64_size

pytestmark: Final = pytest.mark.timeout(420)

_MODEL: Final = "input-audio-model"
_THRESHOLD: Final = "MAX_BASE64_LENGTH_FOR_LOGGING"
_PROVIDER_ERROR: Final = json.dumps(
    {"error": {"type": "invalid_request_error", "code": "synthetic_failure", "message": "synthetic audio failure"}}
).encode()


def _chat_reply() -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
        }
    ).encode()


def _chat_chunks() -> tuple[bytes, ...]:
    identity: Final = "chatcmpl-" + uuid.uuid4().hex
    head: Final = {"id": identity, "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    first: Final = {**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]}
    last: Final = {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return (
        f"data: {json.dumps(first)}\n\n".encode(),
        f"data: {json.dumps(last)}\n\n".encode(),
        b"data: [DONE]\n\n",
    )


def _responses_reply() -> bytes:
    return json.dumps(
        {
            "id": "resp_" + uuid.uuid4().hex,
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-4o-mini",
            "output": [
                {
                    "type": "message",
                    "id": "msg_" + uuid.uuid4().hex,
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
        }
    ).encode()


def _provider(flaky: SimpleQueue[str]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if b"mode=provider-400" in request.body:
            return Reply(status=400, body=_PROVIDER_ERROR)
        if b"mode=provider-500" in request.body:
            return Reply(status=500, body=_PROVIDER_ERROR)
        if b"mode=flaky" in request.body:
            try:
                flaky.get_nowait()
            except Empty:
                pass
            else:
                return Reply(status=500, body=_PROVIDER_ERROR)
        if request.target.startswith("/app"):
            return Reply(body=b'{"ok": true}')
        if request.target.endswith("/responses"):
            return Reply(body=_responses_reply())
        if json.loads(request.body).get("stream"):
            return Reply(content_type="text/event-stream", chunks=_chat_chunks())
        return Reply(body=_chat_reply())

    return respond


def _sink(slow: threading.Event) -> Callable[[Request], Reply]:
    def respond(_request: Request) -> Reply:
        if slow.is_set():
            time.sleep(1.5)
        return Reply()

    return respond


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    provider: Wire
    sink: Wire
    slow_sink: threading.Event
    flaky: SimpleQueue[str]
    sent: list[Request]  # mutable-ok: drain() consumes the queue, later reads must keep earlier requests
    batches: list[Request]  # mutable-ok: drain() consumes the queue, later polls must keep earlier batches

    def provider_bodies(self, marker: str) -> tuple[dict[str, JsonValue], ...]:
        self.sent.extend(self.provider.drain())
        return tuple(json.loads(request.body) for request in self.sent if marker.encode() in request.body)

    def events(self, marker: str) -> tuple[dict[str, JsonValue], ...]:
        self.batches.extend(self.sink.drain())
        delivered: Final = chain.from_iterable(
            json.loads(batch.body) for batch in self.batches if marker.encode() in batch.body
        )
        return tuple(event for event in delivered if marker in json.dumps(event))

    def logged(self, marker: str, count: int = 1) -> tuple[dict[str, JsonValue], ...]:
        return eventually(lambda: self.events(marker), lambda found: len(found) == count, seconds=45)

    def sink_bytes(self) -> bytes:
        self.batches.extend(self.sink.drain())
        return b"".join(batch.body for batch in self.batches)


@contextmanager
def _rig(directory: Path, threshold: str | None, workers: int) -> Iterator[_Rig]:
    flaky: Final[SimpleQueue[str]] = SimpleQueue()
    slow: Final = threading.Event()
    with (
        wire_server(_provider(flaky)) as provider,
        wire_server(_sink(slow)) as sink,
        gateway_from_environment() as shared,
    ):
        config: Final = directory / "input-audio-logging.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": _MODEL,
                            "litellm_params": {
                                "model": "openai/gpt-4o-mini",
                                "api_base": provider.url + "/v1",
                                "api_key": "synthetic-provider-key",
                            },
                        }
                    ],
                    "litellm_settings": {"callbacks": ["generic_api"]},
                    "router_settings": {"disable_cooldowns": True},
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_model_info_refresh": True,
                        "store_prompts_in_spend_logs": True,
                        "proxy_batch_write_at": 1,
                        "pass_through_endpoints": [{"path": "/audio-app", "target": provider.url + "/app"}],
                    },
                }
            )
        )
        overrides: Final = {
            "GENERIC_LOGGER_ENDPOINT": sink.url,
            "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
            "STORE_MODEL_IN_DB": "False",
            "OPENAI_API_BASE": provider.url + "/v1",
            "OPENAI_API_KEY": "synthetic-provider-key",
            **({} if threshold is None else {_THRESHOLD: threshold}),
        }
        unset: Final = (_THRESHOLD, "OPENAI_BASE_URL") if threshold is None else ("OPENAI_BASE_URL",)
        with owned_proxy(
            shared, directory, overrides, config=config, remove_environment=unset, workers=workers
        ) as proxy:
            yield _Rig(proxy, provider, sink, slow, flaky, [], [])


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("input-audio-logging"), None, 2) as running:
        yield running


def _marker() -> str:
    return "mark" + uuid.uuid4().hex


def _clip(marker: str, chars: int) -> str:
    return (marker * (chars // len(marker) + 1))[:chars]


def _audio(data: JsonValue) -> dict[str, JsonValue]:
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}


def _text(text: str) -> dict[str, JsonValue]:
    return {"type": "text", "text": text}


def _placeholder(clip: str) -> str:
    return f"[base64_data truncated: {format_base64_size(len(clip))}]"


def _chat(rig: _Rig, messages: list[JsonValue], key: str | None = None, **fields: JsonValue) -> httpx.Response:
    return rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 0, **fields}, key=key
    )


def _logged_messages(event: Mapping[str, JsonValue]) -> JsonValue:
    return event["messages"]


@pytest.mark.parametrize(
    ("chars", "with_image"),
    [(65, False), (48_000, False), (300_000, False), (300_000, True)],
    ids=["one-over-the-threshold", "small-request", "large-request-of-plain-strings", "large-request-with-a-data-uri"],
)
def test_chat_clip_reaches_the_provider_whole_and_the_log_as_its_size(rig: _Rig, chars: int, with_image: bool) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, chars)
    image: Final = _clip("QUJD", 4000)
    question: Final = _text(f"Transcribe {marker}")
    image_parts: Final[list[JsonValue]] = (
        [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}}] if with_image else []
    )
    logged_image: Final[list[JsonValue]] = (
        [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + _placeholder(image)}}]
        if with_image
        else []
    )
    content: Final[list[JsonValue]] = [question, _audio(clip), *image_parts]

    response: Final = _chat(rig, [{"role": "user", "content": content}])

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [[{"role": "user", "content": content}]]
    (event,) = rig.logged(marker)
    assert _logged_messages(event) == [
        {"role": "user", "content": [question, _audio(_placeholder(clip)), *logged_image]}
    ]
    assert event["status"] == "success"
    assert clip not in json.dumps(event)


def test_streamed_chat_logs_every_clip_of_every_message_as_its_own_size(rig: _Rig) -> None:
    marker: Final = _marker()
    first, second, third = _clip(marker, 70), _clip(marker, 9_000), _clip(marker, 20_001)
    messages: Final[list[JsonValue]] = [
        {"role": "user", "content": [_text(f"Compare {marker}"), _audio(first), _audio(second)]},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": [_audio(third), _text("and this one")]},
    ]

    response: Final = _chat(rig, messages, stream=True)

    assert response.status_code == 200, response.text
    assert response.text.rstrip().endswith("data: [DONE]"), response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    (event,) = rig.logged(marker)
    assert _logged_messages(event) == [
        {
            "role": "user",
            "content": [_text(f"Compare {marker}"), _audio(_placeholder(first)), _audio(_placeholder(second))],
        },
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": [_audio(_placeholder(third)), _text("and this one")]},
    ]
    assert first not in json.dumps(event)


def test_provider_rejection_reaches_the_caller_and_logs_the_clip_as_its_size(rig: _Rig) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, 48_000)
    content: Final[list[JsonValue]] = [_text(f"{marker} mode=provider-400"), _audio(clip)]

    response: Final = _chat(rig, [{"role": "user", "content": content}])

    assert response.status_code == 400, response.text
    assert "synthetic audio failure" in response.text
    assert clip[:128] not in response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [[{"role": "user", "content": content}]]
    (event,) = rig.logged(marker)
    assert _logged_messages(event) == [
        {"role": "user", "content": [_text(f"{marker} mode=provider-400"), _audio(_placeholder(clip))]}
    ]
    assert event["status"] == "failure"
    assert clip not in json.dumps(event)


def test_retry_after_a_logged_failure_resends_the_whole_clip(rig: _Rig) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, 48_000)
    content: Final[list[JsonValue]] = [_text(f"{marker} mode=flaky"), _audio(clip)]
    rig.flaky.put(marker)

    response: Final = _chat(rig, [{"role": "user", "content": content}], num_retries=2)

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [[{"role": "user", "content": content}]] * 2
    events: Final = eventually(
        lambda: rig.events(marker),
        lambda found: any(event["status"] == "success" for event in found),
        seconds=45,
    )
    assert [event["status"] for event in events].count("success") == 1
    assert all(
        _logged_messages(event)
        == [{"role": "user", "content": [_text(f"{marker} mode=flaky"), _audio(_placeholder(clip))]}]
        for event in events
    )
    assert all(clip not in json.dumps(event) for event in events)


def test_responses_input_audio_reaches_the_provider_whole_and_the_log_as_its_size(rig: _Rig) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, 48_000)
    content: Final[list[JsonValue]] = [{"type": "input_text", "text": f"Transcribe {marker}"}, _audio(clip)]

    response: Final = rig.proxy.request(
        "POST", "/v1/responses", {"model": _MODEL, "input": [{"role": "user", "content": content}]}
    )

    assert response.status_code == 200, response.text
    assert [body["input"] for body in rig.provider_bodies(marker)] == [[{"role": "user", "content": content}]]
    (event,) = rig.logged(marker)
    assert _logged_messages(event) == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": f"Transcribe {marker}"}, _audio(_placeholder(clip))],
        }
    ]
    assert clip not in json.dumps(event)


@pytest.mark.parametrize("route", ["/openai/v1/chat/completions", "/audio-app"])
def test_pass_through_forwards_the_clip_whole_and_logs_it_as_its_size(rig: _Rig, route: str) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, 48_000)
    body: Final[dict[str, JsonValue]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": [_text(f"Transcribe {marker}"), _audio(clip)]}],
    }

    response: Final = rig.proxy.request("POST", route, body)

    assert response.status_code == 200, response.text
    assert [sent["messages"] for sent in rig.provider_bodies(marker)] == [body["messages"]]
    (event,) = rig.logged(marker)
    dumped: Final = json.dumps(event)
    assert clip not in dumped
    assert _placeholder(clip) in dumped


def test_pass_through_logs_long_text_under_an_input_audio_key_whole_when_it_is_not_base64(rig: _Rig) -> None:
    marker: Final = _marker()
    prose: Final = f"{marker} these are plain words and not audio " * 8
    body: Final[dict[str, JsonValue]] = {"note": f"keep {marker}", "input_audio": {"data": prose}}

    response: Final = rig.proxy.request("POST", "/audio-app", body)

    assert response.status_code == 200, response.text
    assert list(rig.provider_bodies(marker)) == [body]
    (event,) = rig.logged(marker)
    dumped: Final = json.dumps(event)
    assert prose in dumped
    assert _placeholder(prose) not in dumped


_CLEAN: Final = "QUJD" * 1000


@pytest.mark.parametrize(
    ("data", "logged"),
    [
        ("QUJD" * 16, "QUJD" * 16),
        ("", ""),
        ("data:audio/wav;base64," + _CLEAN, "data:audio/wav;base64," + _placeholder(_CLEAN)),
        (7, 7),
        (None, None),
        (["QUJD" * 100], ["QUJD" * 100]),
        ({"data": "QUJD" * 100}, {"data": "QUJD" * 100}),
    ],
    ids=["at-the-threshold", "empty", "data-uri", "number", "null", "list", "nested-object"],
)
def test_input_audio_data_that_is_not_a_long_raw_string_is_logged_as_before(
    rig: _Rig, data: JsonValue, logged: JsonValue
) -> None:
    marker: Final = _marker()
    content: Final[list[JsonValue]] = [_text(f"Transcribe {marker}"), _audio(data)]

    response: Final = _chat(rig, [{"role": "user", "content": content}])

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [[{"role": "user", "content": content}]]
    (event,) = rig.logged(marker)
    assert _logged_messages(event) == [{"role": "user", "content": [_text(f"Transcribe {marker}"), _audio(logged)]}]


def test_unknown_key_with_a_clip_is_refused_and_no_raw_audio_is_logged(rig: _Rig) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, 48_000)
    content: Final[list[JsonValue]] = [_text(f"Transcribe {marker}"), _audio(clip)]

    response: Final = _chat(rig, [{"role": "user", "content": content}], key="sk-" + uuid.uuid4().hex)

    assert response.status_code == 401, response.text
    assert clip[:128] not in response.text
    assert rig.provider_bodies(marker) == ()
    (event,) = rig.logged(marker)
    assert clip not in json.dumps(event)


def test_spend_row_with_stored_prompts_holds_the_question_and_not_the_clip(rig: _Rig) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, 48_000)
    question: Final = f"Transcribe {marker}"

    response: Final = _chat(rig, [{"role": "user", "content": [_text(question), _audio(clip)]}])

    assert response.status_code == 200, response.text
    rows: Final = eventually(
        lambda: rig.proxy.rows(
            'SELECT messages::text AS messages, proxy_server_request::text AS request FROM "LiteLLM_SpendLogs"'
            " WHERE request_id=%s",
            (response.json()["id"],),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    stored: Final = json.dumps(rows[0])
    assert question in stored
    assert clip[:4096] not in stored


def _assert_logged_clip(configured: _Rig, chars: int, whole: bool) -> None:
    marker: Final = _marker()
    clip: Final = _clip(marker, chars)
    content: Final[list[JsonValue]] = [_text(f"Transcribe {marker}"), _audio(clip)]
    response: Final = _chat(configured, [{"role": "user", "content": content}])
    assert response.status_code == 200, response.text
    assert [body["messages"] for body in configured.provider_bodies(marker)] == [[{"role": "user", "content": content}]]
    (event,) = configured.logged(marker)
    assert _logged_messages(event) == [
        {"role": "user", "content": [_text(f"Transcribe {marker}"), _audio(clip if whole else _placeholder(clip))]}
    ]


@pytest.mark.parametrize(
    ("threshold", "small_is_whole", "large_is_whole"),
    [("0", True, True), ("100000", True, False)],
    ids=["truncation-off", "threshold-raised"],
)
def test_threshold_setting_decides_which_clips_are_logged_whole(
    tmp_path: Path, threshold: str, small_is_whole: bool, large_is_whole: bool
) -> None:
    with _rig(tmp_path, threshold, 1) as configured:
        _assert_logged_clip(configured, 48_000, small_is_whole)
        _assert_logged_clip(configured, 300_000, large_is_whole)


@dataclass(frozen=True, slots=True)
class _Shot:
    marker: str
    clip: str
    path: str
    body: Mapping[str, JsonValue]
    status: int


def _shot(index: int) -> _Shot:
    marker: Final = _marker()
    clip: Final = _clip(marker, 300_000 if index == 0 else 2_000 + 1_500 * index)
    kind: Final = index % 6
    if kind == 2:
        turn: Final[JsonValue] = {
            "role": "user",
            "content": [{"type": "input_text", "text": f"Transcribe {marker}"}, _audio(clip)],
        }
        return _Shot(marker, clip, "/v1/responses", {"model": _MODEL, "input": [turn]}, 200)
    mode: Final = " mode=provider-500" if kind == 4 else ""
    messages: Final[list[JsonValue]] = [
        {"role": "user", "content": [_text(f"Transcribe {marker}{mode}"), _audio(clip)]}
    ]
    if kind == 3:
        return _Shot(marker, clip, "/audio-app", {"model": "gpt-4o-mini", "messages": messages}, 200)
    return _Shot(
        marker,
        clip,
        "/v1/chat/completions",
        {"model": _MODEL, "messages": messages, "num_retries": 0, **({"stream": True} if kind == 1 else {})},
        500 if kind == 4 else 200,
    )


def _assert_shot_logged_once(rig: _Rig, shot: _Shot, events: tuple[dict[str, JsonValue], ...]) -> None:
    assert len(events) == 1, (shot.path, len(events))
    dumped: Final = json.dumps(events[0])
    assert shot.clip not in dumped
    assert _placeholder(shot.clip) in dumped, dumped[:600]
    sent: Final = rig.provider_bodies(shot.marker)
    assert len(sent) == 1, (shot.path, len(sent))
    assert shot.clip in json.dumps(sent[0])


def test_burst_against_a_slow_sink_logs_each_request_once_with_its_own_size(rig: _Rig) -> None:
    shots: Final = tuple(_shot(index) for index in range(30))
    rig.slow_sink.set()
    try:
        with ThreadPoolExecutor(max_workers=len(shots)) as pool:
            statuses: Final = tuple(
                pool.map(lambda shot: rig.proxy.request("POST", shot.path, shot.body).status_code, shots)
            )
        assert statuses == tuple(shot.status for shot in shots)
        delivered: Final = eventually(
            lambda: tuple(rig.events(shot.marker) for shot in shots),
            lambda found: all(len(events) >= 1 for events in found),
            seconds=120,
        )
    finally:
        rig.slow_sink.clear()
    for shot, events in zip(shots, delivered, strict=True):
        _assert_shot_logged_once(rig, shot, events)
    received: Final = rig.sink_bytes()
    assert all(shot.clip.encode() not in received for shot in shots)
