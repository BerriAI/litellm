from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping
from typing import Final

import uvicorn
from pydantic import BaseModel, ConfigDict
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

EVENTS: Final = int(os.environ.get("MOCK_EVENTS", "1000"))
GAP_S: Final = float(os.environ.get("MOCK_GAP_MS", "10")) / 1000
FIRST_TOKEN_S: Final = float(os.environ.get("MOCK_FIRST_TOKEN_MS", "1000")) / 1000
PORT: Final = int(os.environ.get("MOCK_PORT", "8098"))
DELTA: Final[Mapping[str, object]] = {
    "type": "content_block_delta",
    "index": 0,
    "delta": {"type": "text_delta", "text": "lorem ipsum "},
}


class MessagesBody(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    model: str = "claude"


class Counter:
    def __init__(self) -> None:
        self.events: int = 0


SENT: Final = Counter()


def frame(event: str, data: Mapping[str, object]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def message_start(model: str) -> bytes:
    content: Final[list[object]] = []  # mutable-ok: an empty JSON array in the event body
    message: Final[Mapping[str, object]] = {
        "id": "msg_mock",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "usage": {"input_tokens": 12, "output_tokens": 1},
    }
    return frame("message_start", {"type": "message_start", "message": message})


async def anthropic_stream(model: str) -> AsyncIterator[bytes]:
    await asyncio.sleep(FIRST_TOKEN_S)
    yield message_start(model)
    block: Final[Mapping[str, object]] = {"type": "text", "text": ""}
    yield frame("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block})
    for _ in range(EVENTS):
        await asyncio.sleep(GAP_S)
        SENT.events += 1
        yield frame("content_block_delta", DELTA)
    yield frame("content_block_stop", {"type": "content_block_stop", "index": 0})
    stop: Final[Mapping[str, object]] = {"stop_reason": "end_turn", "stop_sequence": None}
    yield frame("message_delta", {"type": "message_delta", "delta": stop, "usage": {"output_tokens": EVENTS}})
    yield frame("message_stop", {"type": "message_stop"})


async def messages(request: Request) -> StreamingResponse:
    body: Final = MessagesBody.model_validate_json(await request.body())
    return StreamingResponse(anthropic_stream(body.model), media_type="text/event-stream")


async def stats(_: Request) -> JSONResponse:
    return JSONResponse({"events": SENT.events})


def app() -> Starlette:
    return Starlette(routes=[Route("/v1/messages", messages, methods=["POST"]), Route("/stats", stats)])


if __name__ == "__main__":
    uvicorn.run(app(), host="127.0.0.1", port=PORT, log_level="warning", access_log=False)
