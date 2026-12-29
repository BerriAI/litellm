import asyncio
import json
import uuid
from collections.abc import Iterator, Mapping
from queue import SimpleQueue
from typing import Final

import pytest
from integration._support.client import eventually, list_value, object_value
from integration._support.openai_wire import chat_reply, responses_reply
from integration._support.wire import Reply, Request, Wire, wire_server
from openai.types.responses.response_output_item import ImageGenerationCall
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger

_LOG_SECONDS: Final = 30
_CALLBACK_LISTS: Final = (
    "litellm.callbacks",
    "litellm.input_callback",
    "litellm.success_callback",
    "litellm.failure_callback",
    "litellm._async_input_callback",
    "litellm._async_success_callback",
    "litellm._async_failure_callback",
    "litellm.utils.callback_list",
)


_PAYLOAD: Final = TypeAdapter(dict[str, object])


class _Recorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self._payloads: Final[SimpleQueue[object]] = SimpleQueue()

    def next(self) -> list[JsonValue]:
        payload: Final = _PAYLOAD.validate_python(self._payloads.get(timeout=_LOG_SECONDS))
        return list_value(json.loads(json.dumps(payload["messages"], default=str)))

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._payloads.put(kwargs["standard_logging_object"])

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._payloads.put(kwargs["standard_logging_object"])


def _provider(request: Request) -> Reply:
    if request.target.endswith("/responses"):
        return responses_reply("resp_" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=False)
    return chat_reply("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", "ok", stream=False)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Wire]:
    """The scripted provider, with no callback left registered in this process by an earlier SDK call."""
    for registered in _CALLBACK_LISTS:
        monkeypatch.setattr(registered, [])
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", True, raising=False)
    with wire_server(_provider) as running:
        yield running


@pytest.fixture
def recorder(provider: Wire, monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    logger: Final = _Recorder()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    return logger


def _image(token: str) -> dict[str, JsonValue]:
    return {"type": "image_url", "image_url": {"url": f"https://files.test/{token}.png"}}


def _chat_history(token: str) -> list[object]:
    return [
        {"role": "user", "content": ({"type": "text", "text": "Draw a cat"}, _image(token))},
        litellm.Message(role="assistant", content="Here it is", images=[{**_image(token), "index": 0}]),
        {"role": "user", "content": "Make it blue"},
    ]


def _sent_once(provider: Wire) -> bytes:
    (sent,) = provider.drain()
    return sent.body


_LOGGED_CHAT: Final = [[{"type": "text", "text": "Draw a cat"}], "Here it is", "Make it blue"]


def test_sync_completion_logs_no_attachment_of_tuple_content_or_a_replayed_reply(
    provider: Wire, recorder: _Recorder
) -> None:
    token: Final = "file" + uuid.uuid4().hex

    litellm.completion(
        model="openai/gpt-4o-mini", messages=_chat_history(token), api_base=provider.url + "/v1", api_key="synthetic"
    )

    logged: Final = recorder.next()
    assert _sent_once(provider).count(token.encode()) == 2
    assert token not in json.dumps(logged)
    assert [object_value(message)["content"] for message in logged] == _LOGGED_CHAT


def test_async_completion_logs_no_attachment_of_tuple_content_or_a_replayed_reply(
    provider: Wire, recorder: _Recorder
) -> None:
    token: Final = "file" + uuid.uuid4().hex

    async def complete() -> list[JsonValue]:
        await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=_chat_history(token),
            api_base=provider.url + "/v1",
            api_key="synthetic",
        )
        return await asyncio.to_thread(recorder.next)

    logged: Final = asyncio.run(complete())
    assert _sent_once(provider).count(token.encode()) == 2
    assert token not in json.dumps(logged)
    assert [object_value(message)["content"] for message in logged] == _LOGGED_CHAT


def _responses_history(token: str) -> list[object]:
    return [
        {"role": "user", "content": [{"type": "input_text", "text": "Draw a cat"}]},
        ImageGenerationCall(id="ig_1", type="image_generation_call", status="completed", result=token),
    ]


def test_sync_responses_log_drops_a_replayed_generated_image_item(provider: Wire, recorder: _Recorder) -> None:
    token: Final = "file" + uuid.uuid4().hex

    litellm.responses(
        model="openai/gpt-4o-mini",
        input=_responses_history(token),
        api_base=provider.url + "/v1",
        api_key="synthetic",
    )

    assert recorder.next() == _responses_history(token)[:1]
    assert token.encode() in _sent_once(provider)


def test_async_responses_log_drops_a_replayed_generated_image_item(provider: Wire, recorder: _Recorder) -> None:
    token: Final = "file" + uuid.uuid4().hex

    async def respond() -> list[JsonValue]:
        await litellm.aresponses(
            model="openai/gpt-4o-mini",
            input=_responses_history(token),
            api_base=provider.url + "/v1",
            api_key="synthetic",
        )
        return await asyncio.to_thread(recorder.next)

    assert asyncio.run(respond()) == _responses_history(token)[:1]
    assert token.encode() in _sent_once(provider)


def _delivered_to(destination: Wire, provider: Wire, question: str, token: str) -> Request:
    litellm.completion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": [{"type": "text", "text": question}, _image(token)]}],
        api_base=provider.url + "/v1",
        api_key="synthetic",
    )
    (delivery,) = eventually(destination.drain, bool, seconds=_LOG_SECONDS)
    assert token.encode() in _sent_once(provider)
    return delivery


def test_helicone_receives_the_text_without_the_image(provider: Wire, monkeypatch: pytest.MonkeyPatch) -> None:
    question, token = "ask" + uuid.uuid4().hex, "file" + uuid.uuid4().hex
    with wire_server(lambda _: Reply()) as helicone:
        monkeypatch.setenv("HELICONE_API_BASE", helicone.url)
        monkeypatch.setenv("HELICONE_API_KEY", "synthetic")
        monkeypatch.setattr(litellm, "success_callback", ["helicone"])

        delivery: Final = _delivered_to(helicone, provider, question, token)

    assert delivery.target == "/oai/v1/log"
    assert question.encode() in delivery.body
    assert token.encode() not in delivery.body


def test_athina_receives_the_text_without_the_provider_format_request(
    provider: Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    question, token = "ask" + uuid.uuid4().hex, "file" + uuid.uuid4().hex
    with wire_server(lambda _: Reply()) as athina:
        monkeypatch.setenv("ATHINA_BASE_URL", athina.url)
        monkeypatch.setenv("ATHINA_API_KEY", "synthetic")
        monkeypatch.setattr(litellm, "success_callback", ["athina"])

        delivery: Final = _delivered_to(athina, provider, question, token)

    logged: Final = _PAYLOAD.validate_json(delivery.body)
    assert logged["prompt"] == [{"role": "user", "content": [{"type": "text", "text": question}]}]
    assert b"complete_input_dict" not in delivery.body
    assert token.encode() not in delivery.body
