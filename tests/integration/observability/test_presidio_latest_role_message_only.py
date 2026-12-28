import json
import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

CARD: Final = "4111-1111-1111-1111"
MASKED_CARD: Final = "<CREDIT_CARD>"
SYSTEM_PROMPT: Final = "You are a helpful assistant."
ASSISTANT_REPLY: Final = "Noted."


def _analyze(request: Request) -> Reply:
    assert request.target == "/analyze", request.target
    text: Final = json.loads(request.body)["text"]
    findings: Final = [
        {"entity_type": "CREDIT_CARD", "start": match.start(), "end": match.end(), "score": 0.95}
        for match in re.finditer(re.escape(CARD), text)
    ]
    return Reply(body=json.dumps(findings).encode())


def _anonymize(request: Request) -> Reply:
    assert request.target == "/anonymize", request.target
    body: Final = json.loads(request.body)
    spans: Final = sorted(body["analyzer_results"], key=lambda item: item["start"])
    pieces: Final = [
        body["text"][(spans[index - 1]["end"] if index else 0) : span["start"]] + f"<{span['entity_type']}>"
        for index, span in enumerate(spans)
    ]
    tail: Final = body["text"][spans[-1]["end"] :] if spans else body["text"]
    return Reply(body=json.dumps({"text": "".join(pieces) + tail, "items": []}).encode())


@dataclass(frozen=True, slots=True)
class Presidio:
    name: str
    analyzer: Wire

    def scanned_texts(self) -> list[str]:
        return [json.loads(request.body)["text"] for request in self.analyzer.drain()]


@contextmanager
def _presidio(gateway: Gateway, action: str, *, latest_only: bool) -> Iterator[Presidio]:
    name: Final = f"presidio-latest-{uuid.uuid4().hex}"
    with wire_server(_analyze) as analyzer, wire_server(_anonymize) as anonymizer:
        created: Final = gateway.request(
            "POST",
            "/guardrails",
            {
                "guardrail": {
                    "guardrail_name": name,
                    "litellm_params": {
                        "guardrail": "presidio",
                        "mode": "pre_call",
                        "default_on": False,
                        "presidio_filter_scope": "input",
                        "presidio_analyzer_api_base": analyzer.url,
                        "presidio_anonymizer_api_base": anonymizer.url,
                        "pii_entities_config": {"CREDIT_CARD": action},
                        "experimental_use_latest_role_message_only": latest_only,
                    },
                }
            },
        )
        assert created.status_code == 200, created.text
        try:
            yield Presidio(name, analyzer)
        finally:
            deleted: Final = gateway.request("DELETE", f"/guardrails/{created.json()['guardrail_id']}")
            assert deleted.status_code == 200, deleted.text


def _sse(payload: Mapping[str, JsonValue]) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def _chat_frame(delta: dict[str, JsonValue], finish: str | None = None) -> bytes:
    return _sse(
        {
            "id": "chatcmpl-latest-only",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


def _chat_reply(stream: bool) -> Reply:
    if stream:
        return Reply(
            content_type="text/event-stream",
            chunks=(
                _chat_frame({"role": "assistant", "content": ""}),
                _chat_frame({"content": ASSISTANT_REPLY}),
                _chat_frame({}, "stop"),
                b"data: [DONE]\n\n",
            ),
        )
    completion: Final = {
        "id": "chatcmpl-latest-only",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": ASSISTANT_REPLY}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
    }
    return Reply(body=json.dumps(completion).encode())


def _response_object(*, completed: bool) -> dict[str, JsonValue]:
    return {
        "id": "resp_latest_only",
        "object": "response",
        "created_at": 1,
        "status": "completed" if completed else "in_progress",
        "model": "gpt-4o-mini",
        "output": [
            {
                "type": "message",
                "id": "msg_latest_only",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": ASSISTANT_REPLY, "annotations": []}],
            }
        ]
        if completed
        else [],
        "usage": {
            "input_tokens": 11,
            "output_tokens": 2,
            "total_tokens": 13,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        if completed
        else None,
    }


def _responses_reply(stream: bool) -> Reply:
    if not stream:
        return Reply(body=json.dumps(_response_object(completed=True)).encode())
    location: Final[dict[str, JsonValue]] = {"item_id": "msg_latest_only", "output_index": 0, "content_index": 0}
    item: Final[dict[str, JsonValue]] = {
        "type": "message",
        "id": "msg_latest_only",
        "status": "in_progress",
        "role": "assistant",
        "content": [],
    }
    part: Final[dict[str, JsonValue]] = {"type": "output_text", "text": ASSISTANT_REPLY, "annotations": []}
    events: Final[tuple[dict[str, JsonValue], ...]] = (
        {"type": "response.created", "response": _response_object(completed=False)},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {"type": "response.content_part.added", **location, "part": {**part, "text": ""}},
        {"type": "response.output_text.delta", **location, "delta": ASSISTANT_REPLY},
        {"type": "response.output_text.done", **location, "text": ASSISTANT_REPLY},
        {"type": "response.content_part.done", **location, "part": part},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {**item, "status": "completed", "content": [part]},
        },
        {"type": "response.completed", "response": _response_object(completed=True)},
    )
    return Reply(
        content_type="text/event-stream",
        chunks=tuple(
            f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': number})}\n\n".encode()
            for number, event in enumerate(events)
        ),
    )


def _provider(request: Request) -> Reply:
    stream: Final = bool(json.loads(request.body).get("stream"))
    match request.target:
        case "/v1/chat/completions":
            return _chat_reply(stream)
        case "/v1/responses":
            return _responses_reply(stream)
        case _:
            raise AssertionError(request.target)


@contextmanager
def _model(gateway: Gateway) -> Iterator[tuple[str, Wire]]:
    with wire_server(_provider) as provider, gateway.scenario() as scenario:
        yield scenario.model(api_base=f"{provider.url}/v1"), provider


def _forwarded_messages(provider: Wire) -> list[dict[str, JsonValue]]:
    received: Final = provider.drain()
    assert len(received) == 1, received
    body: Final = json.loads(received[0].body)
    if "messages" in body:
        return body["messages"]
    instructions: Final = body.get("instructions")
    system: Final = [{"role": "system", "content": instructions}] if instructions else []
    return [*system, *(item for item in body["input"] if isinstance(item, dict) and "content" in item)]


def _content_text(message: Mapping[str, JsonValue]) -> str:
    content: Final = message["content"]
    if isinstance(content, str):
        return content
    assert isinstance(content, list), content
    return "".join(str(part["text"]) for part in content if isinstance(part, dict) and "text" in part)


def _history(older: str, latest: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": older},
        {"role": "assistant", "content": ASSISTANT_REPLY},
        {"role": "user", "content": latest},
    ]


def test_chat_scans_and_masks_only_the_latest_user_message(gateway: Gateway) -> None:
    older: Final = f"{uuid.uuid4().hex} my old card is {CARD}"
    latest: Final = f"{uuid.uuid4().hex} my new card is {CARD}"
    with _presidio(gateway, "MASK", latest_only=True) as presidio, _model(gateway) as (model, provider):
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "guardrails": [presidio.name], "messages": _history(older, latest)},
        )
        assert response.status_code == 200, response.text
        forwarded: Final = [_content_text(message) for message in _forwarded_messages(provider)]
        assert presidio.scanned_texts() == [latest]
        assert forwarded == [SYSTEM_PROMPT, older, ASSISTANT_REPLY, latest.replace(CARD, MASKED_CARD)]


def test_chat_without_the_flag_still_scans_and_masks_the_whole_history(gateway: Gateway) -> None:
    older: Final = f"{uuid.uuid4().hex} my old card is {CARD}"
    latest: Final = f"{uuid.uuid4().hex} my new card is {CARD}"
    with _presidio(gateway, "MASK", latest_only=False) as presidio, _model(gateway) as (model, provider):
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "guardrails": [presidio.name], "messages": _history(older, latest)},
        )
        assert response.status_code == 200, response.text
        forwarded: Final = [_content_text(message) for message in _forwarded_messages(provider)]
        assert sorted(presidio.scanned_texts()) == sorted([SYSTEM_PROMPT, older, ASSISTANT_REPLY, latest])
        assert forwarded == [
            SYSTEM_PROMPT,
            older.replace(CARD, MASKED_CARD),
            ASSISTANT_REPLY,
            latest.replace(CARD, MASKED_CARD),
        ]


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_messages_endpoint_scans_and_masks_only_the_latest_user_message(gateway: Gateway, stream: bool) -> None:
    older: Final = f"{uuid.uuid4().hex} my old card is {CARD}"
    latest: Final = f"{uuid.uuid4().hex} my new card is {CARD}"
    with _presidio(gateway, "MASK", latest_only=True) as presidio, _model(gateway) as (model, provider):
        response: Final = gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 64,
                "stream": stream,
                "guardrails": [presidio.name],
                "system": SYSTEM_PROMPT,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": older}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ASSISTANT_REPLY}]},
                    {"role": "user", "content": [{"type": "text", "text": latest}]},
                ],
            },
        )
        assert response.status_code == 200, response.text
        forwarded: Final = [_content_text(message) for message in _forwarded_messages(provider)]
        assert presidio.scanned_texts() == [latest]
        assert forwarded == [SYSTEM_PROMPT, older, ASSISTANT_REPLY, latest.replace(CARD, MASKED_CARD)]


def test_block_ignores_a_card_in_older_history_and_blocks_one_in_the_latest_message(gateway: Gateway) -> None:
    clean: Final = f"{uuid.uuid4().hex} what is the weather today"
    with _presidio(gateway, "BLOCK", latest_only=True) as presidio, _model(gateway) as (model, _provider_wire):
        older_card: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "guardrails": [presidio.name], "messages": _history(f"my card is {CARD}", clean)},
        )
        assert older_card.status_code == 200, older_card.text
        assert presidio.scanned_texts() == [clean]
        latest_card: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "guardrails": [presidio.name], "messages": _history(clean, f"my card is {CARD}")},
        )
        assert latest_card.status_code == 400, latest_card.text
        assert "CREDIT_CARD" in latest_card.text, latest_card.text
        assert presidio.scanned_texts() == [f"my card is {CARD}"]


def test_tool_results_after_the_latest_user_message_are_not_scanned(gateway: Gateway) -> None:
    question: Final = f"{uuid.uuid4().hex} read the notes file"
    tool_output: Final = f"notes: card {CARD}"
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_notes", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_notes", "content": tool_output},
    ]
    with _presidio(gateway, "MASK", latest_only=True) as presidio, _model(gateway) as (model, provider):
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "guardrails": [presidio.name], "messages": messages},
        )
        assert response.status_code == 200, response.text
        forwarded: Final = _forwarded_messages(provider)
        assert presidio.scanned_texts() == [question]
        assert _content_text(forwarded[-1]) == tool_output
