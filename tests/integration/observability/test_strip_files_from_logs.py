import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(420)

_MODEL: Final = "strip-files-model"
_CLAUDE: Final = "strip-files-claude"
_SETTING: Final = "strip_base64_files_from_logs"
_PROVIDER_ERROR: Final = json.dumps(
    {"error": {"type": "invalid_request_error", "code": "synthetic_failure", "message": "synthetic file failure"}}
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


def _messages_reply() -> bytes:
    return json.dumps(
        {
            "id": "msg_" + uuid.uuid4().hex,
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 4},
        }
    ).encode()


def _provider(request: Request) -> Reply:
    if b"mode=provider-400" in request.body:
        return Reply(status=400, body=_PROVIDER_ERROR)
    if request.target.endswith("/messages"):
        return Reply(body=_messages_reply())
    if request.target.endswith("/responses"):
        return Reply(body=_responses_reply())
    if json.loads(request.body).get("stream"):
        return Reply(content_type="text/event-stream", chunks=_chat_chunks())
    return Reply(body=_chat_reply())


def _sink(_request: Request) -> Reply:
    return Reply()


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    provider: Wire
    sink: Wire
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

    def logged(self, marker: str) -> dict[str, JsonValue]:
        (event,) = eventually(lambda: self.events(marker), lambda found: len(found) == 1, seconds=45)
        return event


@contextmanager
def _rig(directory: Path, settings: dict[str, JsonValue], threshold: str | None = None) -> Iterator[_Rig]:
    with wire_server(_provider) as provider, wire_server(_sink) as sink, gateway_from_environment() as shared:
        config: Final = directory / "strip-files-from-logs.yaml"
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
                        },
                        {
                            "model_name": _CLAUDE,
                            "litellm_params": {
                                "model": "anthropic/claude-sonnet-4-5",
                                "api_base": provider.url,
                                "api_key": "synthetic-provider-key",
                            },
                        },
                    ],
                    "litellm_settings": {"callbacks": ["generic_api"], **settings},
                    "router_settings": {"disable_cooldowns": True},
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_model_info_refresh": True,
                    },
                }
            )
        )
        overrides: Final = {
            "GENERIC_LOGGER_ENDPOINT": sink.url,
            "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
            "STORE_MODEL_IN_DB": "False",
            **({} if threshold is None else {"MAX_BASE64_LENGTH_FOR_LOGGING": threshold}),
        }
        unset: Final = ("OPENAI_BASE_URL", *(() if threshold is not None else ("MAX_BASE64_LENGTH_FOR_LOGGING",)))
        with owned_proxy(shared, directory, overrides, config=config, remove_environment=unset, workers=2) as proxy:
            yield _Rig(proxy, provider, sink, [], [])


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("strip-files-on"), {_SETTING: True}) as running:
        yield running


def _marker() -> str:
    return "mark" + uuid.uuid4().hex


def _blob(marker: str, chars: int = 4000) -> str:
    return (marker * (chars // len(marker) + 1))[:chars]


def _text(text: str) -> dict[str, JsonValue]:
    return {"type": "text", "text": text}


def _chat_attachments(blob: str) -> list[JsonValue]:
    return [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + blob}},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        {"type": "file", "file": {"filename": "scan.pdf", "file_data": "data:application/pdf;base64," + blob}},
        {"type": "input_audio", "input_audio": {"data": blob, "format": "wav"}},
    ]


def test_chat_attachments_reach_the_provider_whole_and_the_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    blob: Final = _blob(marker)
    question: Final = _text(f"Describe {marker}")
    closing: Final = _text("Five words")
    messages: Final[list[JsonValue]] = [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": [question, *_chat_attachments(blob), closing]},
    ]

    response: Final = rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 0}
    )

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    event: Final = rig.logged(marker)
    assert event["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": [question, closing]},
    ]
    assert event["status"] == "success"
    assert "base64" not in json.dumps(event["messages"])


def test_streamed_chat_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"Describe {marker}")
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_chat_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "stream": True, "num_retries": 0}
    )

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    assert rig.logged(marker)["messages"] == [{"role": "user", "content": [question]}]


def test_provider_rejection_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"{marker} mode=provider-400")
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_chat_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 0}
    )

    assert response.status_code == 400, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    event: Final = rig.logged(marker)
    assert event["status"] == "failure"
    assert event["messages"] == [{"role": "user", "content": [question]}]


def test_responses_attachments_reach_the_provider_whole_and_the_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    blob: Final = _blob(marker)
    question: Final[dict[str, JsonValue]] = {"type": "input_text", "text": f"Describe {marker}"}
    image: Final[dict[str, JsonValue]] = {"type": "input_image", "image_url": "data:image/png;base64," + blob}
    seen: Final[dict[str, JsonValue]] = {"type": "input_text", "text": "a scanned page"}
    call: Final[dict[str, JsonValue]] = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "look",
        "arguments": "{}",
    }
    items: Final[list[JsonValue]] = [
        {
            "role": "user",
            "content": [
                question,
                image,
                {"type": "input_file", "filename": "scan.pdf", "file_data": "data:application/pdf;base64," + blob},
                {"type": "input_audio", "input_audio": {"data": blob, "format": "wav"}},
            ],
        },
        call,
        {"type": "function_call_output", "call_id": "call_1", "output": [seen, image]},
    ]

    response: Final = rig.proxy.request("POST", "/v1/responses", {"model": _MODEL, "input": items})

    assert response.status_code == 200, response.text
    assert [body["input"] for body in rig.provider_bodies(marker)] == [items]
    assert rig.logged(marker)["messages"] == [
        {"role": "user", "content": [question]},
        call,
        {"type": "function_call_output", "call_id": "call_1", "output": [seen]},
    ]


def test_messages_attachments_reach_the_provider_whole_and_the_log_keeps_text_and_tool_blocks(rig: _Rig) -> None:
    marker: Final = _marker()
    blob: Final = _blob(marker)
    image: Final[dict[str, JsonValue]] = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": blob},
    }
    document: Final[dict[str, JsonValue]] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": blob},
    }
    question: Final = _text(f"Describe {marker}")
    tool_use: Final[dict[str, JsonValue]] = {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {"q": "cat"}}
    result_text: Final = _text("a cat")
    messages: Final[list[JsonValue]] = [
        {"role": "user", "content": [question, image, document]},
        {"role": "assistant", "content": [tool_use]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [result_text, image]}],
        },
    ]

    response: Final = rig.proxy.request(
        "POST", "/v1/messages", {"model": _CLAUDE, "max_tokens": 16, "messages": messages}
    )

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    assert rig.logged(marker)["messages"] == [
        {"role": "user", "content": [question]},
        {"role": "assistant", "content": [tool_use]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [result_text]}]},
    ]


@pytest.mark.parametrize("settings", [{}, {_SETTING: False}], ids=["setting-absent", "setting-false"])
def test_log_keeps_every_part_when_the_setting_is_off(tmp_path: Path, settings: dict[str, JsonValue]) -> None:
    with _rig(tmp_path, settings) as configured:
        marker: Final = _marker()
        question: Final = _text(f"Describe {marker}")
        messages: Final[list[JsonValue]] = [
            {"role": "user", "content": [question, {"type": "image_url", "image_url": {"url": "https://x.test/c.png"}}]}
        ]

        response: Final = configured.proxy.request(
            "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 0}
        )

        assert response.status_code == 200, response.text
        assert configured.logged(marker)["messages"] == messages


def test_log_keeps_only_the_text_when_base64_truncation_is_off(tmp_path: Path) -> None:
    with _rig(tmp_path, {_SETTING: True}, threshold="0") as configured:
        marker: Final = _marker()
        question: Final = _text(f"Describe {marker}")
        messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_chat_attachments(_blob(marker))]}]

        response: Final = configured.proxy.request(
            "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 2}
        )

        assert response.status_code == 200, response.text
        assert [body["messages"] for body in configured.provider_bodies(marker)] == [messages]
        assert configured.logged(marker)["messages"] == [{"role": "user", "content": [question]}]
