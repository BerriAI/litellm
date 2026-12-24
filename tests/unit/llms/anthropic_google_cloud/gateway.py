import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.vertex_llm_base import GoogleProjectNotResolvedError
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES

WORKSPACE: Final = "wrkspc_01TEST"
PROJECT: Final = "claude-project"
INVOKE_BASE: Final = (
    f"https://claude.googleapis.com/v1/projects/{PROJECT}/locations/global/workspaces/{WORKSPACE}/invoke"
)
MESSAGES_URL: Final = f"{INVOKE_BASE}/v1/messages"
GOOGLE_TOKEN: Final = "<GOOGLE_ACCESS_TOKEN>"
MINTED_TOKEN: Final = "<MINTED_GOOGLE_ACCESS_TOKEN>"
MINTED_ASYNC_TOKEN: Final = "<MINTED_ASYNC_GOOGLE_ACCESS_TOKEN>"


def resolved_project(project_id: str | None, credentials_project: str | None) -> str:
    project: Final = project_id or credentials_project
    if project is None:
        raise GoogleProjectNotResolvedError()
    return project


@dataclass(frozen=True, slots=True)
class GoogleTokens:
    token: str = MINTED_TOKEN
    credentials_project: str | None = "project-of-the-credentials"

    def get_access_token(self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None) -> tuple[str, str]:
        return self.token, resolved_project(project_id, self.credentials_project)

    async def get_access_token_async(
        self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None
    ) -> tuple[str, str]:
        return self.token, resolved_project(project_id, self.credentials_project)


@dataclass(frozen=True, slots=True)
class AsyncOnlyGoogleTokens:
    token: str = MINTED_ASYNC_TOKEN
    credentials_project: str | None = "project-of-the-credentials"

    def get_access_token(self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None) -> tuple[str, str]:
        raise AssertionError("a blocking token mint ran on the event loop")

    async def get_access_token_async(
        self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None
    ) -> tuple[str, str]:
        return self.token, resolved_project(project_id, self.credentials_project)


@dataclass(frozen=True, slots=True)
class NoGoogleTokens:
    def get_access_token(self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None) -> tuple[str, str]:
        raise AssertionError("minted a Google token from the proxy's credentials")

    async def get_access_token_async(
        self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None
    ) -> tuple[str, str]:
        raise AssertionError("minted a Google token from the proxy's credentials")


def message(usage: Mapping[str, object], content: tuple[Mapping[str, object], ...]) -> dict[str, object]:
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": list(content),
        "stop_reason": "tool_use" if any(block["type"] == "tool_use" for block in content) else "end_turn",
        "stop_sequence": None,
        "usage": dict(usage),
    }


TEXT_REPLY: Final = message({"input_tokens": 12, "output_tokens": 3}, ({"type": "text", "text": "ok"},))


def _sse(events: tuple[Mapping[str, object], ...]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


TEXT_STREAM: Final = _sse(
    (
        {"type": "message_start", "message": {**TEXT_REPLY, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    )
)


def tool_call_stream(tool_name: str) -> bytes:
    return _sse(
        (
            {"type": "message_start", "message": {**TEXT_REPLY, "content": [], "stop_reason": None}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_01", "name": tool_name, "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 9},
            },
            {"type": "message_stop"},
        )
    )


@dataclass(frozen=True, slots=True)
class SentRequest:
    url: str
    headers: httpx.Headers
    body: dict[str, object]


@dataclass(frozen=True, slots=True)
class Gateway:
    reply: Mapping[str, object] = field(default_factory=lambda: TEXT_REPLY)
    sent: list[SentRequest] = field(default_factory=list)
    stream_calls_the_first_tool: bool = False

    def _stream(self, body: Mapping[str, object]) -> bytes:
        tools: Final = body.get("tools")
        if self.stream_calls_the_first_tool and isinstance(tools, list) and tools:
            return tool_call_stream(tools[0]["name"])
        return TEXT_STREAM

    def _respond(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content or b"{}")
        self.sent.append(SentRequest(url=str(request.url), headers=request.headers, body=body))
        if body.get("stream") is True:
            return httpx.Response(200, content=self._stream(body), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=dict(self.reply))

    def sync_client(self) -> HTTPHandler:
        return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(self._respond)))

    def async_client(self) -> AsyncHTTPHandler:
        handler: Final = AsyncHTTPHandler()
        handler.client = httpx.AsyncClient(transport=httpx.MockTransport(self._respond))
        return handler
