import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
from _s3_v2_support import RecordingS3Sink, collect_payloads, s3_config
from integration._support.client import Gateway, JsonValue
from integration._support.process import owned_proxy
from integration._support.vertex import service_account_json
from integration._support.wire import Reply, Request, wire_server
from pydantic import BaseModel, ConfigDict

_BACKEND: Final = "gemini-3.8-flash"
_PROJECT: Final = "scripted-project"
_LOCATION: Final = "us-central1"
_STREAM_TARGET: Final = ":streamGenerateContent?alt=sse"
_UNARY_TARGET: Final = ":generateContent"
_USAGE: Final[dict[str, JsonValue]] = {"promptTokenCount": 4, "candidatesTokenCount": 4, "totalTokenCount": 8}
_ISSUE: Final = "https://github.com/BerriAI/litellm/issues/55303"
_BUG: Final = f"BUG: the request log omits the Vertex responseId on this streamed route {_ISSUE}"


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str


class _Content(BaseModel):
    model_config = ConfigDict(frozen=True)

    parts: tuple[_Part, ...]


class _GeminiRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    contents: tuple[_Content, ...]


def _response_id(marker: str) -> str:
    return f"vertex-{marker}"


def _frame(marker: str, text: str, last: bool) -> dict[str, JsonValue]:
    candidate: Final[dict[str, JsonValue]] = {
        "content": {"role": "model", "parts": [{"text": text}]},
        "index": 0,
        **({"finishReason": "STOP"} if last else {}),
    }
    return {
        "candidates": [candidate],
        "modelVersion": _BACKEND,
        "responseId": _response_id(marker),
        **({"usageMetadata": _USAGE} if last else {}),
    }


def _sse(frame: dict[str, JsonValue]) -> bytes:
    return f"data: {json.dumps(frame)}\r\n\r\n".encode()


def _marker(request: Request) -> str:
    return _GeminiRequest.model_validate_json(request.body).contents[0].parts[0].text


def _peer(request: Request) -> Reply:
    if request.target == "/_oauth/token":
        return Reply(
            body=json.dumps({"access_token": "scripted-token", "token_type": "Bearer", "expires_in": 3600}).encode(),
        )
    if request.target.endswith(_STREAM_TARGET):
        return Reply(
            content_type="text/event-stream",
            chunks=(_sse(_frame(_marker(request), "hel", False)), _sse(_frame(_marker(request), "lo", True))),
        )
    if request.target.endswith(_UNARY_TARGET):
        return Reply(body=json.dumps(_frame(_marker(request), "hello", True)).encode())
    return Reply(status=404, body=json.dumps({"error": f"unscripted target {request.target}"}).encode())


def _chat(candidate: Gateway, model: str, key: str, marker: str) -> httpx.Response:
    return candidate.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": marker}]},
        key=key,
    )


def _chat_stream(candidate: Gateway, model: str, key: str, marker: str) -> httpx.Response:
    return candidate.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": marker}], "stream": True},
        key=key,
    )


def _messages(candidate: Gateway, model: str, key: str, marker: str) -> httpx.Response:
    return candidate.request(
        "POST",
        "/v1/messages",
        {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": marker}]},
        key=key,
    )


def _messages_stream(candidate: Gateway, model: str, key: str, marker: str) -> httpx.Response:
    return candidate.request(
        "POST",
        "/v1/messages",
        {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": marker}], "stream": True},
        key=key,
    )


def _generate_content(candidate: Gateway, model: str, key: str, marker: str) -> httpx.Response:
    return candidate.request(
        "POST",
        f"/v1beta/models/{model}:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": marker}]}]},
        key=key,
    )


def _generate_content_stream(candidate: Gateway, model: str, key: str, marker: str) -> httpx.Response:
    return candidate.request(
        "POST",
        f"/v1beta/models/{model}:streamGenerateContent?alt=sse",
        {"contents": [{"role": "user", "parts": [{"text": marker}]}]},
        key=key,
    )


_ROUTES: Final[Mapping[str, Callable[[Gateway, str, str, str], httpx.Response]]] = {
    "chat": _chat,
    "chat_stream": _chat_stream,
    "messages": _messages,
    "messages_stream": _messages_stream,
    "generate_content": _generate_content,
    "generate_content_stream": _generate_content_stream,
}


@dataclass(frozen=True, slots=True)
class _RequestLogs:
    response_ids: Mapping[str, str]
    records: tuple[str, ...]


@pytest.fixture(scope="module")
def request_logs(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_RequestLogs]:
    markers: Final = {route: f"{route}-{uuid.uuid4().hex}" for route in _ROUTES}
    sink: Final = RecordingS3Sink()
    workdir: Final[Path] = tmp_path_factory.mktemp("vertex-response-id")
    with wire_server(_peer) as vertex, wire_server(sink.respond) as bucket:
        config: Final = s3_config(workdir, bucket.url, {}, settings={"num_retries": 0})
        with (
            owned_proxy(
                session_gateway,
                workdir,
                {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "2"},
                config=config,
            ) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(
                model=f"vertex_ai/{_BACKEND}",
                api_base=vertex.url,
                api_key=None,
                vertex_project=_PROJECT,
                vertex_location=_LOCATION,
                vertex_credentials=service_account_json(_PROJECT, vertex.url),
                num_retries=0,
            )
            key: Final = scenario.key(models=[model])
            for route, send in _ROUTES.items():
                response = send(candidate, model, key, markers[route])
                if response.status_code != 200:
                    pytest.fail(f"{route} returned {response.status_code}: {response.text}")
            try:
                payloads: Final = collect_payloads(sink, len(_ROUTES))
            except AssertionError as error:
                pytest.fail(f"request log records were not delivered: {error}")
            yield _RequestLogs(
                response_ids={route: _response_id(marker) for route, marker in markers.items()},
                records=tuple(json.dumps(payload) for payload in payloads),
            )


def _assert_logged(request_logs: _RequestLogs, route: str) -> None:
    response_id: Final = request_logs.response_ids[route]
    assert any(response_id in record for record in request_logs.records), (
        f"no request log record contains the Vertex responseId {response_id} of the {route} call"
    )


@pytest.mark.parametrize("route", ["chat", "chat_stream", "messages", "generate_content"])
def test_guard_request_log_keeps_the_vertex_response_id(request_logs: _RequestLogs, route: str) -> None:
    _assert_logged(request_logs, route)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_BUG)
def test_regression_streamed_messages_request_log_keeps_the_vertex_response_id(request_logs: _RequestLogs) -> None:
    _assert_logged(request_logs, "messages_stream")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_BUG)
def test_regression_streamed_generate_content_request_log_keeps_the_vertex_response_id(
    request_logs: _RequestLogs,
) -> None:
    _assert_logged(request_logs, "generate_content_stream")
