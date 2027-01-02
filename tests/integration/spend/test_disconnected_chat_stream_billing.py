import asyncio
import base64
import contextlib
import json
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from queue import SimpleQueue
from types import MappingProxyType
from typing import Final

import httpx
import pytest
from integration._support.client import Gateway, eventually, object_value
from integration._support.database import read_rows
from integration._support.openai_wire import responses_reply, responses_stream
from integration._support.upstream import _aws_event_frame
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

INPUT_RATE: Final = 0.001
OUTPUT_RATE: Final = 0.002
ANTHROPIC_MODEL: Final = "claude-haiku-4-5"
BEDROCK_MODEL: Final = "anthropic.claude-haiku-4-5-20251001-v1:0"


def _anthropic_event(payload: dict[str, JsonValue]) -> bytes:
    return f"event: {payload['type']}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _bedrock_invoke_event(payload: dict[str, JsonValue]) -> bytes:
    encoded: Final = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    return _aws_event_frame("chunk", {"bytes": encoded}, "", "")


def _anthropic_stream(message_id: str) -> tuple[bytes, ...]:
    return _anthropic_frames(message_id, _anthropic_event)


def _bedrock_invoke_stream(message_id: str) -> tuple[bytes, ...]:
    return _anthropic_frames(message_id, _bedrock_invoke_event)


def _anthropic_frames(message_id: str, frame: Callable[[dict[str, JsonValue]], bytes]) -> tuple[bytes, ...]:
    started: Final = frame(
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": ANTHROPIC_MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 40, "output_tokens": 1},
            },
        }
    ) + frame({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    answered: Final = (
        frame({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "late"}})
        + frame({"type": "content_block_stop", "index": 0})
        + frame({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}})
        + frame({"type": "message_stop"})
    )
    return (started, answered)


def _anthropic_message(message_id: str) -> bytes:
    return json.dumps(
        {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": ANTHROPIC_MODEL,
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 1},
        }
    ).encode()


def _openai_stalled_stream(identity: str) -> tuple[bytes, ...]:
    return responses_stream(identity, "gpt-4o-mini", "late answer")


def _openai_answer(identity: str) -> Reply:
    return responses_reply(identity, "gpt-4o-mini", "done", stream=False)


def _asks_for_a_stream(request: Request) -> bool:
    return json.loads(request.body).get("stream") is True


def _asks_bedrock_for_a_stream(request: Request) -> bool:
    return request.target.endswith("/invoke-with-response-stream")


@dataclass(frozen=True, slots=True)
class _Provider:
    deployment: Mapping[str, JsonValue]
    api_base_path: str
    target_prefix: str
    is_stream: Callable[[Request], bool]
    stream_content_type: str
    stalled_stream: Callable[[str], tuple[bytes, ...]]
    answer: Callable[[str], Reply]
    bills_abandoned_attempt: bool
    first_attempt_holds_its_first_event: bool


BEDROCK_INVOKE: Final = _Provider(
    deployment=MappingProxyType(
        {
            "model": f"bedrock/invoke/{BEDROCK_MODEL}",
            "aws_access_key_id": "scripted-access-key-id",
            "aws_secret_access_key": "scripted-secret-access-key",
            "aws_region_name": "us-east-1",
        }
    ),
    api_base_path="",
    target_prefix=f"/model/{BEDROCK_MODEL}/invoke",
    is_stream=_asks_bedrock_for_a_stream,
    stream_content_type="application/vnd.amazon.eventstream",
    stalled_stream=_bedrock_invoke_stream,
    answer=lambda identity: Reply(body=_anthropic_message(identity)),
    bills_abandoned_attempt=False,
    first_attempt_holds_its_first_event=True,
)
OPENAI_COMPATIBLE_HOST: Final = _Provider(
    deployment=MappingProxyType({"model_info": {"mode": "responses"}}),
    api_base_path="/v1",
    target_prefix="/v1/responses",
    is_stream=_asks_for_a_stream,
    stream_content_type="text/event-stream",
    stalled_stream=_openai_stalled_stream,
    answer=_openai_answer,
    bills_abandoned_attempt=True,
    first_attempt_holds_its_first_event=False,
)
ANTHROPIC: Final = _Provider(
    deployment=MappingProxyType({"model": f"anthropic/{ANTHROPIC_MODEL}", "api_key": "synthetic-anthropic-key"}),
    api_base_path="",
    target_prefix="/v1/messages",
    is_stream=_asks_for_a_stream,
    stream_content_type="text/event-stream",
    stalled_stream=_anthropic_stream,
    answer=lambda identity: Reply(body=_anthropic_message(identity)),
    bills_abandoned_attempt=True,
    first_attempt_holds_its_first_event=True,
)


def _rows_for_key(key: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        'SELECT request_id, status, prompt_tokens, metadata FROM "LiteLLM_SpendLogs" WHERE api_key=%s '
        'ORDER BY "startTime", request_id',
        (sha256(key.encode()).hexdigest(),),
    )


async def _leave_once_the_retry_is_sent(
    gateway: Gateway, model: str, key: str, call_id: str, retry_sent: threading.Event
) -> None:
    async with httpx.AsyncClient(base_url=str(gateway.client.base_url), timeout=60) as client:
        request: Final = asyncio.ensure_future(
            client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "left during the retry"}],
                    "stream": True,
                    "stream_ttft_timeout": 3,
                },
                headers={"Authorization": f"Bearer {key}", "x-litellm-call-id": call_id},
            )
        )
        assert await asyncio.to_thread(retry_sent.wait, 30), "the router never retried the stalled attempt"
        _ = request.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            _ = await request


@pytest.mark.parametrize(
    "provider",
    [
        pytest.param(BEDROCK_INVOKE, id="bedrock-invoke"),
        pytest.param(OPENAI_COMPATIBLE_HOST, id="openai-compatible-host"),
        pytest.param(ANTHROPIC, id="anthropic"),
    ],
)
@pytest.mark.timeout(180)
def test_a_chat_stream_left_after_a_stream_ttft_timeout_retry_bills_the_abandoned_attempt_only_where_the_provider_does(
    gateway: Gateway, provider: _Provider
) -> None:
    upstream_may_answer: Final = threading.Event()
    retry_sent: Final = threading.Event()
    streamed_attempts: Final[SimpleQueue[str]] = SimpleQueue()

    def respond(request: Request) -> Reply:
        if request.target == "/v1/models":
            return Reply(body=json.dumps({"object": "list", "data": []}).encode())
        assert request.target.startswith(provider.target_prefix), request.target
        identity: Final = f"call_{uuid.uuid4().hex}"
        if not provider.is_stream(request):
            return provider.answer(identity)
        streamed_attempts.put(identity)
        is_retry: Final = streamed_attempts.qsize() == 2
        if is_retry:
            retry_sent.set()
        holds_first_event: Final = is_retry or provider.first_attempt_holds_its_first_event
        return Reply(
            content_type=provider.stream_content_type,
            chunks=provider.stalled_stream(identity),
            gate_before_first=upstream_may_answer if holds_first_event else None,
            gate_after_first=None if holds_first_event else upstream_may_answer,
        )

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            api_base=f"{wire.url}{provider.api_base_path}",
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
            num_retries=1,
            **provider.deployment,
        )
        key: Final = scenario.key(models=[model])
        call_id: Final = str(uuid.uuid4())
        try:
            asyncio.run(_leave_once_the_retry_is_sent(gateway, model, key, call_id, retry_sent))
            follow_up: Final = gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "sent after the caller left"}]},
                key=key,
            )
            assert follow_up.status_code == 200, follow_up.text
            rows: Final = eventually(
                lambda: _rows_for_key(key),
                lambda values: {"failure", "success"} <= {row["status"] for row in values},
                seconds=70,
                return_last_on_timeout=True,
            )
        finally:
            upstream_may_answer.set()

        failures: Final = [row for row in rows if row["status"] == "failure"]
        expected: Final = (call_id, f"{call_id}-attempt-0") if provider.bills_abandoned_attempt else (call_id,)
        assert sorted(str(row["request_id"]) for row in failures) == sorted(expected), (
            f"the attempt the router abandoned at its deadline is billed only where the provider bills it, got {rows}"
        )
        assert all(int(str(row["prompt_tokens"])) > 0 for row in failures), failures
        caller_row: Final = next(row for row in failures if row["request_id"] == call_id)
        metadata: Final = caller_row["metadata"]
        error_information: Final = object_value(
            object_value(json.loads(metadata) if isinstance(metadata, str) else metadata)["error_information"]
        )
        assert error_information["error_code"] == "499", error_information
        assert streamed_attempts.qsize() == 2, "the request must have been retried exactly once before the caller left"
