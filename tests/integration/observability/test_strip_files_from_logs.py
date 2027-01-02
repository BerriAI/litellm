import json
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.anthropic_sse import message_stream, stream_reply
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.openai_wire import openai_error, responses_reply
from integration._support.process import OwnedProxy, WorkerHealthcheck, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

from litellm.constants import PROXY_CONFIG_RELOAD_INTERVAL_SECONDS

pytestmark: Final = pytest.mark.timeout(420)

_MODEL: Final = "strip-files-model"
_CLAUDE: Final = "strip-files-claude"
_BROKEN: Final = "strip-files-broken"
_GUARD: Final = "strip-files-guard"
_JUDGE: Final = "strip-files-judge"
_AUTO: Final = "strip-files-auto"
_SETTING: Final = "strip_base64_files_from_logs"
_PROVIDER_ERROR: Final = json.dumps(
    {"error": {"type": "invalid_request_error", "code": "synthetic_failure", "message": "synthetic file failure"}}
).encode()


def _chat_reply(text: str = "ok") -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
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
    if request.target.startswith("/broken/"):
        return openai_error(500)
    if request.target.startswith("/judge/"):
        return Reply(body=_chat_reply(json.dumps({"tier": "COMPLEX"})))
    streamed: Final = json.loads(request.body).get("stream") is True
    if request.target.endswith("/messages"):
        if streamed:
            return stream_reply(message_stream("msg_" + uuid.uuid4().hex, "claude-sonnet-4-5", "ok"))
        return Reply(body=_messages_reply())
    if request.target.endswith("/responses"):
        return responses_reply("resp_" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=streamed)
    if streamed:
        return Reply(content_type="text/event-stream", chunks=_chat_chunks())
    return Reply(body=_chat_reply())


def _sink(_request: Request) -> Reply:
    return Reply()


def _allow(_request: Request) -> Reply:
    return Reply(body=json.dumps({"action": "NONE"}).encode())


def _attachment_traces(event: dict[str, JsonValue], marker: str) -> tuple[str, ...]:
    """What *event* still holds of an attachment: bytes made of the repeated marker, a name, or a truncated stub."""
    logged: Final = json.dumps(event)
    return tuple(
        trace
        for trace in (marker * 2, "cat.png", "scan.pdf", "plot.png", "screen.png", "base64_data truncated")
        if trace in logged
    )


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    provider: Wire
    sink: Wire
    guard: Wire
    sent: list[Request]  # mutable-ok: drain() consumes the queue, later reads must keep earlier requests
    batches: list[Request]  # mutable-ok: drain() consumes the queue, later polls must keep earlier batches
    checked: list[Request]  # mutable-ok: drain() consumes the queue, later reads must keep earlier requests

    @property
    def proxy(self) -> Gateway:
        return self.owned.gateway

    def provider_bodies(self, marker: str) -> tuple[dict[str, JsonValue], ...]:
        self.sent.extend(self.provider.drain())
        return tuple(json.loads(request.body) for request in self.sent if marker.encode() in request.body)

    def guardrail_bodies(self, marker: str) -> tuple[dict[str, JsonValue], ...]:
        self.checked.extend(self.guard.drain())
        return tuple(json.loads(request.body) for request in self.checked if marker.encode() in request.body)

    def events(self, marker: str) -> tuple[dict[str, JsonValue], ...]:
        self.batches.extend(self.sink.drain())
        delivered: Final = chain.from_iterable(
            json.loads(batch.body) for batch in self.batches if marker.encode() in batch.body
        )
        return tuple(event for event in delivered if marker in json.dumps(event))

    def logged(self, marker: str) -> dict[str, JsonValue]:
        (event,) = eventually(lambda: self.events(marker), lambda found: len(found) == 1, seconds=45)
        return event

    def stripped(self, marker: str) -> dict[str, JsonValue]:
        """The one event logged for *marker*, with no trace of an attachment in any of its fields."""
        event: Final = self.logged(marker)
        assert _attachment_traces(event, marker) == (), event
        return event


def _deployment(name: str, model: str, api_base: str) -> dict[str, JsonValue]:
    return {"model_name": name, "litellm_params": {"model": model, "api_base": api_base, "api_key": "synthetic-key"}}


@contextmanager
def _rig(
    directory: Path,
    settings: dict[str, JsonValue],
    threshold: str | None = None,
    store_model_in_db: bool = False,
    healthcheck: WorkerHealthcheck = WorkerHealthcheck.STRICT,
) -> Iterator[_Rig]:
    with (
        wire_server(_provider) as provider,
        wire_server(_sink) as sink,
        wire_server(_allow) as guard,
        gateway_from_environment() as shared,
    ):
        config: Final = directory / "strip-files-from-logs.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        _deployment(_MODEL, "openai/gpt-4o-mini", provider.url + "/v1"),
                        _deployment(_CLAUDE, "anthropic/claude-sonnet-4-5", provider.url),
                        _deployment(_BROKEN, "openai/gpt-4o-mini", provider.url + "/broken/v1"),
                        _deployment(_JUDGE, "openai/gpt-4o-mini", provider.url + "/judge/v1"),
                        {
                            "model_name": _AUTO,
                            "litellm_params": {
                                "model": "auto_router/complexity_router",
                                "complexity_router_config": {
                                    "classifier_type": "llm",
                                    "classifier_llm_config": {"model": _JUDGE, "timeout_ms": 20000},
                                    "tiers": dict.fromkeys(("SIMPLE", "MEDIUM", "COMPLEX", "REASONING"), _MODEL),
                                },
                            },
                        },
                    ],
                    "litellm_settings": {"callbacks": ["generic_api"], **settings},
                    "guardrails": [
                        {
                            "guardrail_name": _GUARD,
                            "litellm_params": {
                                "guardrail": "generic_guardrail_api",
                                "mode": "pre_call",
                                "default_on": False,
                                "api_base": guard.url,
                                "api_key": "synthetic-guardrail-key",
                            },
                        }
                    ],
                    "router_settings": {"disable_cooldowns": True, "fallbacks": [{_BROKEN: [_MODEL]}]},
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_model_info_refresh": True,
                        "store_prompts_in_spend_logs": True,
                    },
                }
            )
        )
        overrides: Final = {
            "GENERIC_LOGGER_ENDPOINT": sink.url,
            "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
            "STORE_MODEL_IN_DB": str(store_model_in_db),
            **({} if threshold is None else {"MAX_BASE64_LENGTH_FOR_LOGGING": threshold}),
        }
        unset: Final = ("OPENAI_BASE_URL", *(() if threshold is not None else ("MAX_BASE64_LENGTH_FOR_LOGGING",)))
        with owned_proxy_process(
            shared, directory, overrides, config=config, remove_environment=unset, workers=2, healthcheck=healthcheck
        ) as owned:
            yield _Rig(owned, provider, sink, guard, [], [], [])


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
    event: Final = rig.stripped(marker)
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
    assert rig.stripped(marker)["messages"] == [{"role": "user", "content": [question]}]


def test_provider_rejection_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"{marker} mode=provider-400")
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_chat_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 0}
    )

    assert response.status_code == 400, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    event: Final = rig.stripped(marker)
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
    assert rig.stripped(marker)["messages"] == [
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
    assert rig.stripped(marker)["messages"] == [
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


def test_auto_router_classifier_event_holds_the_attachments_when_the_setting_is_absent(tmp_path: Path) -> None:
    with _rig(tmp_path, {}) as configured:
        marker: Final = _marker()
        messages: Final = _auto_routed(configured, marker)

        classifier: Final = _classifier_event(configured, marker)

        assert object_value(classifier["originating_request_masked"])["messages"] == messages
        assert _attachment_traces(classifier, marker)[:3] == (marker * 2, "cat.png", "scan.pdf")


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
        assert configured.stripped(marker)["messages"] == [{"role": "user", "content": [question]}]


def _anthropic_attachments(blob: str) -> list[JsonValue]:
    return [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": blob}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": blob}},
    ]


def _responses_attachments(blob: str) -> list[JsonValue]:
    return [
        {"type": "input_image", "image_url": "data:image/png;base64," + blob},
        {"type": "input_file", "filename": "scan.pdf", "file_data": "data:application/pdf;base64," + blob},
    ]


def test_streamed_messages_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"Describe {marker}")
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_anthropic_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request(
        "POST", "/v1/messages", {"model": _CLAUDE, "max_tokens": 16, "stream": True, "messages": messages}
    )

    assert response.status_code == 200, response.text
    assert "message_stop" in response.text, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    assert rig.stripped(marker)["messages"] == [{"role": "user", "content": [question]}]


def test_streamed_responses_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final[dict[str, JsonValue]] = {"type": "input_text", "text": f"Describe {marker}"}
    items: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_responses_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request("POST", "/v1/responses", {"model": _MODEL, "input": items, "stream": True})

    assert response.status_code == 200, response.text
    assert "response.completed" in response.text, response.text
    assert [body["input"] for body in rig.provider_bodies(marker)] == [items]
    assert rig.stripped(marker)["messages"] == [{"role": "user", "content": [question]}]


def test_messages_provider_rejection_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"{marker} mode=provider-400")
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_anthropic_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request(
        "POST", "/v1/messages", {"model": _CLAUDE, "max_tokens": 16, "messages": messages}
    )

    assert response.status_code == 400, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    event: Final = rig.stripped(marker)
    assert event["status"] == "failure"
    assert event["messages"] == [{"role": "user", "content": [question]}]


def test_responses_provider_rejection_log_keeps_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final[dict[str, JsonValue]] = {"type": "input_text", "text": f"{marker} mode=provider-400"}
    items: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_responses_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request("POST", "/v1/responses", {"model": _MODEL, "input": items})

    assert response.status_code == 400, response.text
    assert [body["input"] for body in rig.provider_bodies(marker)] == [items]
    event: Final = rig.stripped(marker)
    assert event["status"] == "failure"
    assert event["messages"] == [{"role": "user", "content": [question]}]


def test_guardrail_and_spend_log_keep_the_attachments_the_log_drops(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"Describe {marker}")
    attachments: Final = _chat_attachments(_blob(marker))
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *attachments]}]

    response: Final = rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": _MODEL, "messages": messages, "num_retries": 0, "guardrails": [_GUARD]},
    )

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    assert [body["structured_messages"] for body in rig.guardrail_bodies(marker)] == [messages]
    stored: Final = eventually(
        lambda: rig.proxy.rows(
            'SELECT proxy_server_request FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (response.json()["id"],)
        ),
        lambda rows: len(rows) == 1,
        seconds=70,
    )
    stored_messages: Final = list_value(object_value(stored[0]["proxy_server_request"])["messages"])
    assert [object_value(part)["type"] for part in list_value(object_value(stored_messages[0])["content"])] == [
        "text",
        *(object_value(part)["type"] for part in attachments),
    ]
    assert rig.stripped(marker)["messages"] == [{"role": "user", "content": [question]}]


def test_fallback_after_a_failed_attempt_resends_the_attachments_and_logs_only_the_text(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final = _text(f"Describe {marker}")
    messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_chat_attachments(_blob(marker))]}]

    response: Final = rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _BROKEN, "messages": messages, "num_retries": 0}
    )

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages, messages]
    events: Final = eventually(lambda: rig.events(marker), lambda found: len(found) == 2, seconds=45)
    assert sorted((event["status"], json.dumps(event["messages"])) for event in events) == [
        ("failure", json.dumps([{"role": "user", "content": [question]}])),
        ("success", json.dumps([{"role": "user", "content": [question]}])),
    ], events
    assert [_attachment_traces(event, marker) for event in events] == [(), ()], events


def _classifier_event(configured: _Rig, marker: str) -> dict[str, JsonValue]:
    """The event of the auto-router's own classifier call, once the caller's event has been logged as well."""
    events: Final = eventually(lambda: configured.events(marker), lambda found: len(found) == 2, seconds=45)
    (classifier,) = (event for event in events if "originating_request_masked" in event)
    return classifier


def _auto_routed(configured: _Rig, marker: str) -> list[JsonValue]:
    messages: Final[list[JsonValue]] = [
        {"role": "user", "content": [_text(f"Describe {marker}"), *_chat_attachments(_blob(marker))]}
    ]
    response: Final = configured.proxy.request(
        "POST", "/v1/chat/completions", {"model": _AUTO, "messages": messages, "num_retries": 0}
    )
    assert response.status_code == 200, response.text
    assert messages in [body["messages"] for body in configured.provider_bodies(marker)]
    return messages


def test_auto_router_classifier_event_holds_only_the_text_of_the_classified_request(rig: _Rig) -> None:
    marker: Final = _marker()
    _auto_routed(rig, marker)

    classifier: Final = _classifier_event(rig, marker)

    assert [_attachment_traces(event, marker) for event in rig.events(marker)] == [(), ()]
    assert object_value(classifier["originating_request_masked"])["messages"] == [
        {"role": "user", "content": [_text(f"Describe {marker}")]}
    ]


def test_replayed_assistant_media_reaches_the_provider_whole_and_the_log_keeps_the_transcript(rig: _Rig) -> None:
    marker: Final = _marker()
    blob: Final = _blob(marker)
    question: Final[dict[str, JsonValue]] = {"role": "user", "content": f"Continue {marker}"}
    spoken: Final[dict[str, JsonValue]] = {"id": "audio_1", "expires_at": 1, "transcript": "It is a cat"}
    reply: Final[dict[str, JsonValue]] = {"role": "assistant", "content": "Here it is"}
    image: Final[dict[str, JsonValue]] = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + blob},
        "index": 0,
    }
    messages: Final[list[JsonValue]] = [
        {"role": "user", "content": "Draw a cat"},
        {**reply, "images": [image], "audio": {**spoken, "data": blob}},
        question,
    ]

    response: Final = rig.proxy.request(
        "POST", "/v1/chat/completions", {"model": _MODEL, "messages": messages, "num_retries": 0}
    )

    assert response.status_code == 200, response.text
    assert [body["messages"] for body in rig.provider_bodies(marker)] == [messages]
    assert rig.stripped(marker)["messages"] == [
        {"role": "user", "content": "Draw a cat"},
        {**reply, "images": [], "audio": spoken},
        question,
    ]


def test_replayed_tool_items_reach_the_provider_whole_and_the_log_drops_their_images(rig: _Rig) -> None:
    marker: Final = _marker()
    question: Final[dict[str, JsonValue]] = {
        "role": "user",
        "content": [{"type": "input_text", "text": f"Continue {marker}"}],
    }
    code: Final[dict[str, JsonValue]] = {
        "type": "code_interpreter_call",
        "id": "ci_1",
        "code": "plot()",
        "container_id": "cntr_1",
        "status": "completed",
    }
    printed: Final[dict[str, JsonValue]] = {"type": "logs", "logs": "done"}
    click: Final[dict[str, JsonValue]] = {"type": "computer_call_output", "call_id": "call_1"}
    items: Final[list[JsonValue]] = [
        question,
        {**code, "outputs": [printed, {"type": "image", "url": "https://files.test/plot.png"}]},
        {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": _blob(marker)},
        {**click, "output": {"type": "computer_screenshot", "image_url": "https://files.test/screen.png"}},
    ]

    response: Final = rig.proxy.request("POST", "/v1/responses", {"model": _MODEL, "input": items})

    assert response.status_code == 200, response.text
    assert [body["input"] for body in rig.provider_bodies(marker)] == [items]
    assert rig.stripped(marker)["messages"] == [question, {**code, "outputs": [printed]}, click]


def _burst_request(surface: str, marker: str) -> tuple[str, dict[str, JsonValue], list[JsonValue]]:
    blob: Final = _blob(marker)
    match surface:
        case "chat" | "chat-stream":
            question: Final = _text(f"Describe {marker}")
            messages: Final[list[JsonValue]] = [{"role": "user", "content": [question, *_chat_attachments(blob)]}]
            body: Final[dict[str, JsonValue]] = {"model": _MODEL, "messages": messages, "num_retries": 0}
            return (
                "/v1/chat/completions",
                {**body, "stream": surface == "chat-stream"},
                [{"role": "user", "content": [question]}],
            )
        case "messages":
            text: Final = _text(f"Describe {marker}")
            content: Final[list[JsonValue]] = [text, *_anthropic_attachments(blob)]
            return (
                "/v1/messages",
                {"model": _CLAUDE, "max_tokens": 16, "messages": [{"role": "user", "content": content}]},
                [{"role": "user", "content": [text]}],
            )
        case _:
            item: Final[dict[str, JsonValue]] = {"type": "input_text", "text": f"Describe {marker}"}
            parts: Final[list[JsonValue]] = [item, *_responses_attachments(blob)]
            return (
                "/v1/responses",
                {"model": _MODEL, "input": [{"role": "user", "content": parts}]},
                [{"role": "user", "content": [item]}],
            )


def test_concurrent_requests_on_every_endpoint_each_log_once_without_attachments(rig: _Rig) -> None:
    cases: Final = tuple(
        (surface, _marker()) for surface, _ in product(("chat", "chat-stream", "messages", "responses"), range(6))
    )

    def send(case: tuple[str, str]) -> int:
        path, body, _ = _burst_request(*case)
        return rig.proxy.request("POST", path, body).status_code

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        statuses: Final = tuple(pool.map(send, cases))

    assert statuses == (200,) * len(cases)
    delivered: Final = eventually(
        lambda: tuple(len(rig.events(marker)) for _, marker in cases),
        lambda counts: all(count >= 1 for count in counts),
        seconds=60,
    )
    assert delivered == (1,) * len(cases)
    assert [rig.stripped(marker)["messages"] for _, marker in cases] == [_burst_request(*case)[2] for case in cases]


def _fresh_request(proxy: Gateway, body: dict[str, JsonValue]) -> httpx.Response:
    with httpx.Client(
        base_url=str(proxy.client.base_url),
        timeout=30,
        trust_env=False,
        limits=httpx.Limits(max_keepalive_connections=0),
    ) as client:
        return client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {proxy.key}"})


def _logged_parts(configured: _Rig) -> list[JsonValue]:
    marker: Final = _marker()
    messages: Final[list[JsonValue]] = [
        {"role": "user", "content": [_text(f"Describe {marker}"), *_chat_attachments(_blob(marker))]}
    ]
    response: Final = _fresh_request(configured.proxy, {"model": _MODEL, "messages": messages, "num_retries": 0})
    assert response.status_code == 200, response.text
    (logged,) = list_value(configured.logged(marker)["messages"])
    return [object_value(part)["type"] for part in list_value(object_value(logged)["content"])]


def _on_each_worker(configured: _Rig, read: Callable[[], list[JsonValue]], expected: list[JsonValue]) -> None:
    first, second = sorted(eventually(configured.owned.worker_pids, lambda pids: len(pids) == 2, seconds=120))
    with configured.owned.suspended(second):
        eventually(read, lambda logged: logged == expected, seconds=2 * PROXY_CONFIG_RELOAD_INTERVAL_SECONDS + 30)
    with configured.owned.suspended(first):
        eventually(read, lambda logged: logged == expected, seconds=2 * PROXY_CONFIG_RELOAD_INTERVAL_SECONDS + 30)


def test_switching_the_setting_from_the_admin_api_applies_on_every_worker(tmp_path: Path) -> None:
    with _rig(tmp_path, {}, store_model_in_db=True, healthcheck=WorkerHealthcheck.LENIENT) as configured:
        every_part: Final[list[JsonValue]] = ["text", "image_url", "image_url", "file", "input_audio"]
        _on_each_worker(configured, lambda: _logged_parts(configured), every_part)

        configured.proxy.post(
            "/config/field/update", {"field_name": _SETTING, "field_value": True, "config_type": "general_settings"}
        )
        listed: Final = [
            object_value(field)
            for field in list_value(
                configured.proxy.request("GET", "/config/list?config_type=general_settings").raise_for_status().json()
            )
            if object_value(field)["field_name"] == _SETTING
        ]
        assert [(field["field_type"], field["field_value"]) for field in listed] == [("Boolean", True)], listed
        _on_each_worker(configured, lambda: _logged_parts(configured), ["text"])

        configured.proxy.post(
            "/config/field/update", {"field_name": _SETTING, "field_value": False, "config_type": "general_settings"}
        )
        _on_each_worker(configured, lambda: _logged_parts(configured), every_part)
